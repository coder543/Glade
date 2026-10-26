import tempfile
import unittest
from pathlib import Path

from run_qualification_queue import owned_destination, prepare_jobs, terminal_status


class QualificationQueueTests(unittest.TestCase):
    def test_job_ids_cannot_collide_on_case_insensitive_storage(self):
        with self.assertRaises(ValueError):
            prepare_jobs([dict(id='Job', arguments=[]), dict(id='job', arguments=[])], 'session')

    def test_new_session_staging_rewrites_only_documents_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/'bundle'
            source.mkdir()
            jobs = prepare_jobs([
                dict(id='first', arguments=['--model', 'models/asr', '--audio', 'existing.wav'],
                     transfers=[dict(source=str(source), destination='models/asr')]),
                dict(id='second', arguments=['--model', 'models/asr', '--audio', 'existing.wav']),
                dict(id='shared', arguments=['--group-model', 'models/asr', '--audio', 'existing.wav'])
            ], 'session')
            self.assertEqual(jobs[0]['arguments'], [
                '--model', 'session/inputs/models/asr', '--audio', 'existing.wav'])
            self.assertEqual(jobs[1]['arguments'], jobs[0]['arguments'])
            self.assertEqual(jobs[2]['arguments'][1], 'models/asr')
            self.assertEqual(jobs[0]['transfers'][0]['destination'], 'session/inputs/models/asr')

    def test_overlapping_and_unsafe_transfers_are_rejected_before_copy(self):
        with tempfile.TemporaryDirectory() as source:
            for destinations in [('model', 'MODEL'), ('model', 'model/weights'),
                                 ('model/weights', 'model'), ('model', '../escape'),
                                 ('é', 'e\u0301')]:
                jobs = [dict(id=str(i), arguments=[], transfers=[
                    dict(source=source, destination=destination)])
                    for i, destination in enumerate(destinations)]
                with self.subTest(destinations=destinations), self.assertRaises(ValueError):
                    prepare_jobs(jobs, 'session')

    def test_copy_cannot_target_an_existing_model_outside_session(self):
        for destination in ['models/existing', 'session/../models', '/models', 'session2/file']:
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                owned_destination('session', destination)

    def test_rejection_is_terminal_and_acknowledgements_must_match(self):
        self.assertFalse(terminal_status(dict(id='job', state='running'), 'job'))
        for state in ['rejected', 'failed', 'complete']:
            self.assertTrue(terminal_status(dict(id='job', state=state), 'job'))
        for status in [dict(id='other', state='complete'), dict(id='job', state='unknown')]:
            with self.assertRaises(ValueError):
                terminal_status(status, 'job')


if __name__ == '__main__':
    unittest.main()
