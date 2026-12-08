"""Regression tests for idempotent task creation in Controller and Store."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import sys
import tempfile
import threading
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
        # Fail inside the INSERT transaction, not while opening the connection.
        for table in ('tasks', 'spans', 'events'):
            for key in (None, 'req-insert-failure'):
                with self.subTest(table=table, request_key=key):
                    with self.store.connect() as db:
                        db.execute(f"CREATE TRIGGER reject_insert BEFORE INSERT ON {table} "
                                   "BEGIN SELECT RAISE(ABORT, 'injected insert failure'); END")
                    try:
                        with self.assertRaisesRegex(sqlite3.IntegrityError, 'injected insert failure'):
                            self.store.create('任务', '说明', _DummyModel().identity(),
                                              kind='general', request_key=key)
                        self.assert_creation_counts(0)
                    finally:
                        with self.store.connect() as db:
                            db.execute('DROP TRIGGER reject_insert')

    def assert_creation_counts(self, expected):
        with self.store.connect() as db:
            for table in ('tasks', 'spans', 'events'):
                self.assertEqual(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0],
                                 expected, table)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE kind='created'").fetchone()[0],
                             expected)

    def concurrent_creates(self, **second_changes):
        # Separate connections and real writes; the barrier forces both preflight
        # reads to finish before either INSERT. No timing-dependent sleeps.
        barrier = threading.Barrier(2)
        def submit(changes):
            store = Store(self._tmp.name)
            real_existing = store.existing_request
            first = True
            def synchronized(*args, **kwargs):
                nonlocal first
                result = real_existing(*args, **kwargs)
                if first:
                    first = False
                    barrier.wait(timeout=10)
                return result
            params = dict(title='并发任务', prompt='任务说明', service=_DummyModel().identity(),
                          kind='general', request_key='req-real-concurrent', budget={'max_calls': 8})
            params.update(changes)
            with mock.patch.object(store, 'existing_request', side_effect=synchronized):
                try:
                    return store.create(**params)
                except ValueError as error:
                    return error
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, ({}, second_changes)))
        self.assert_creation_counts(1)
        return results

    def test_real_concurrent_identical_submissions_return_one_task(self):
        first, second = self.concurrent_creates()
        self.assertEqual(first['id'], second['id'])

    def test_real_concurrent_changed_content_is_rejected(self):
        results = self.concurrent_creates(prompt='不同说明')
        errors = [r for r in results if isinstance(r, ValueError)]
        self.assertEqual(len(errors), 1)
        self.assertIn('不同的任务内容', str(errors[0]))

    def test_real_concurrent_changed_budget_is_rejected(self):
        results = self.concurrent_creates(budget={'max_calls': 4})
        errors = [r for r in results if isinstance(r, ValueError)]
        self.assertEqual(len(errors), 1)
        self.assertIn('不能修改原预算', str(errors[0]))

    def test_creation_event_failure_can_be_retried_cleanly(self):
        with self.store.connect() as db:
            db.execute("CREATE TRIGGER reject_event BEFORE INSERT ON events "
                       "BEGIN SELECT RAISE(ABORT, 'event unavailable'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'event unavailable'):
            self.controller.create('任务', '说明', request_key='req-event-retry')
        self.assert_creation_counts(0)
        with self.store.connect() as db:
            db.execute('DROP TRIGGER reject_event')
        first = self.controller.create('任务', '说明', request_key='req-event-retry')
        retry = self.controller.create('任务', '说明', request_key='req-event-retry')
        self.assertEqual(first['id'], retry['id'])
        self.assert_creation_counts(1)

    def test_retry_succeeds_when_queue_is_full(self):
        first = self.controller.create('任务', '说明', request_key='req-full-queue')
        for i in range(11):
            self.controller.create(str(i), '说明')
        with self.assertRaisesRegex(ValueError, '等待队列已满'):
            self.controller.create('新任务', '说明')
        retry = self.controller.create('任务', '说明', request_key='req-full-queue')
        self.assertEqual(first['id'], retry['id'])
        self.assert_creation_counts(12)

    def test_retry_compares_normalized_attachments_and_budget(self):
        files = [{'name': 'b.txt', 'data': 'Yg=='}, {'name': 'a.txt', 'data': 'YQ=='}]
        first = self.controller.create('任务', '说明', request_key='req-normalized', attachments=files)
        retry = self.controller.create('任务', '说明', request_key='req-normalized',
                                       attachments=list(reversed(files)),
                                       budget={'max_calls': 8, 'deadline': None})
        self.assertEqual(first['id'], retry['id'])
        self.assert_creation_counts(1)

    def test_same_key_rejects_changed_submission_fields(self):
        params = dict(title='任务', prompt='说明', kind='general', request_key='req-changed-fields',
                      attachments=[{'name': 'a.txt', 'data': 'YQ=='}],
                      budget={'max_calls': 8, 'deadline': 2_000_000_000})
        self.controller.create(**params)
        changes = [dict(title='另一个任务'), dict(prompt='不同说明'), dict(kind='webpage'),
                   dict(attachments=[{'name': 'a.txt', 'data': 'Yg=='}]),
                   dict(attachments=[{'name': 'b.txt', 'data': 'YQ=='}]),
                   dict(budget={'max_calls': 8, 'deadline': 2_000_000_001})]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.controller.create(**{**params, **change})
        self.controller.configure(type('OtherModel', (), {'identity': lambda self: {'model': 'other'}})())
        with self.assertRaisesRegex(ValueError, '不同的任务内容'):
            self.controller.create(**params)
        self.assert_creation_counts(1)

    def test_retry_does_not_requeue_cancelled_task(self):
        first = self.controller.create('任务', '说明', request_key='req-cancelled-task')
        self.controller.action(first['id'], 'cancel')
        retry = self.controller.create('任务', '说明', request_key='req-cancelled-task')
        self.assertEqual(retry['id'], first['id'])
        self.assertEqual(retry['status'], 'cancelled')
        self.assertEqual(len(self.store.tasks()), 1)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM spans WHERE finished IS NULL").fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
