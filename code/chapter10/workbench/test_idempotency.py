"""Regression tests for idempotent task creation in Controller and Store."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

WORKBENCH = Path(__file__).resolve().parent
if str(WORKBENCH) not in sys.path:
    sys.path.insert(0, str(WORKBENCH))

from controller import Controller  # noqa: E402
from store import Store  # noqa: E402


class _DummyModel:
    def identity(self):
        return {'base': 'http://127.0.0.1:8000/v1', 'model': 'test-model'}


class _DummyRuntime:
    def stop(self, ident):
        pass

    def close(self):
        pass


class IdempotentCreateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(self._tmp.name)
        self.controller = Controller(self.store, _DummyRuntime(), slots=1, max_calls=8)
        self.controller.configure(_DummyModel())

    def tearDown(self):
        self.controller.shutdown()
        self._tmp.cleanup()

    def test_retry_with_partial_budget_under_custom_max_calls(self):
        budget = {'deadline': 2_000_000_000}
        first = self.controller.create(
            '演示任务', '请生成摘要', kind='general',
            request_key='req-partial-budget-01', budget=budget,
        )
        retry = self.controller.create(
            '演示任务', '请生成摘要', kind='general',
            request_key='req-partial-budget-01', budget=budget,
        )
        self.assertEqual(retry['id'], first['id'])
        self.assertEqual(first['budget'], {'max_calls': 8, 'deadline': 2_000_000_000})

    def test_retry_with_omitted_budget_under_custom_max_calls(self):
        first = self.controller.create(
            '默认预算任务', '请生成摘要', kind='general',
            request_key='req-default-budget-01', budget=None,
        )
        retry = self.controller.create(
            '默认预算任务', '请生成摘要', kind='general',
            request_key='req-default-budget-01', budget=None,
        )
        self.assertEqual(retry['id'], first['id'])
        self.assertEqual(first['budget'], {'max_calls': 8, 'deadline': None})

    def test_retry_rejects_omitting_previously_custom_budget(self):
        self.controller.create(
            '限额任务', '请生成摘要', kind='general',
            request_key='req-custom-budget-01', budget={'max_calls': 4},
        )
        with self.assertRaisesRegex(ValueError, '不能修改原预算'):
            self.controller.create(
                '限额任务', '请生成摘要', kind='general',
                request_key='req-custom-budget-01', budget=None,
            )

    def test_store_create_handles_concurrent_request_key_collision(self):
        service = _DummyModel().identity()
        budget = {'max_calls': 8, 'deadline': None}
        existing = self.store.create(
            '并发任务', '请生成摘要', service,
            kind='general', request_key='req-race-key-0001', budget=budget,
        )
        real_existing = self.store.existing_request
        calls = {'n': 0}

        def racy_existing(*args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 1:
                return None  # Simulate TOCTOU window before INSERT
            return real_existing(*args, **kwargs)

        with mock.patch.object(self.store, 'existing_request', side_effect=racy_existing):
            duplicate = self.store.create(
                '并发任务', '请生成摘要', service,
                kind='general', request_key='req-race-key-0001', budget=budget,
            )
        self.assertEqual(duplicate['id'], existing['id'])

    def test_store_create_rejects_conflicting_payload_on_collision(self):
        service = _DummyModel().identity()
        budget = {'max_calls': 8, 'deadline': None}
        self.store.create(
            '并发任务', '原始说明', service,
            kind='general', request_key='req-race-key-0002', budget=budget,
        )
        real_existing = self.store.existing_request
        calls = {'n': 0}

        def racy_existing(*args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 1:
                return None
            return real_existing(*args, **kwargs)

        with mock.patch.object(self.store, 'existing_request', side_effect=racy_existing):
            with self.assertRaisesRegex(ValueError, '不同的任务内容'):
                self.store.create(
                    '并发任务', '改过的说明', service,
                    kind='general', request_key='req-race-key-0002', budget=budget,
                )

    def test_store_create_reraises_unrelated_integrity_error(self):
        service = _DummyModel().identity()
        with mock.patch.object(self.store, 'connect', side_effect=sqlite3.IntegrityError('boom')):
            with self.assertRaises(sqlite3.IntegrityError):
                self.store.create('无幂等键', '说明', service, kind='general')


if __name__ == '__main__':
    unittest.main()
