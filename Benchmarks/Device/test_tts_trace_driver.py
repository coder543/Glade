"""Model-free checks for complete TTS trace coverage and stage attribution."""
import importlib.util
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).parent))
from run_tts_device import analyze, app_arguments, argument_parser, benchmark_scope, validate_arguments, validate_report_scope


def table(path,fields,records):
    root=ET.Element('trace-query-result');schema=ET.SubElement(root,'schema')
    for field in fields:ET.SubElement(ET.SubElement(schema,'col'),'mnemonic').text=field
    for record in records:
        row=ET.SubElement(root,'row')
        for field in fields:ET.SubElement(row,'value').text=str(record.get(field,''))
    ET.ElementTree(root).write(path)


class TTSTraceTests(unittest.TestCase):
    def fixture(self,root,omit=None,duplicate=False):
        posts=[]
        def pair(identifier,name,start,end,category='Kokoro'):
            for event,at in [('Begin',start),('End',end)]:
                posts.append(dict(identifier=identifier,name=name,time=at,category=category,
                    subsystem='Glade',process='GladeBenchmark (123)',message='',**{'event-type':event}))
        pair('scope','TTS recording',0,1_000_000_000,'DeviceBenchmark')
        for i,stage in enumerate(('text','prosody','acoustic','vocoder')):
            if stage != omit:pair(stage,'Kokoro '+stage,100_000_000*i,100_000_000*i+90_000_000)
        if duplicate:posts += [dict(e) for e in posts]
        table(root/'signposts.xml',['identifier','name','time','category','subsystem','process','message','event-type'],posts)
        table(root/'ane.xml',['event-label','start','duration'],[{'event-label':'Neural Engine Prediction','start':10_000_000,'duration':50_000_000}])
        table(root/'gpu.xml',['process','start','duration'],[{'process':'OtherApp (42)','start':10_000_000,'duration':40_000_000},
            {'process':'GladeBenchmark (123)','start':310_000_000,'duration':40_000_000}])
        return {'family':'kokoro','runs':[{'recording_scope_seconds':1,'stage_calls':dict.fromkeys(('text','prosody','acoustic','vocoder'),1)}]}
    def test_complete_temporal_attribution_and_gpu_process_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);result=analyze(root,self.fixture(root))
            self.assertEqual(result['runs'][0]['ane_predictions'],1)
            self.assertEqual(result['runs'][0]['target_gpu_intervals'],1)
            self.assertEqual(result['runs'][0]['stages']['Kokoro vocoder']['gpu_intervals'],1)
    def test_missing_stage_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'missed expected'):analyze(root,self.fixture(root,omit='acoustic'))
    def test_duplicate_table_projections_not_double_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);result=analyze(root,self.fixture(root,duplicate=True))
            self.assertEqual(result['runs'][0]['stages']['Kokoro text']['calls'],1)
    def test_display_name_is_derived_from_target_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);report=self.fixture(root)
            for file in ('signposts.xml','gpu.xml'):
                path=root/file;path.write_text(path.read_text().replace('GladeBenchmark (123)','Glade Benchmark (123)'))
            result=analyze(root,report)
            self.assertEqual(result['process'],'Glade Benchmark (123)')
            self.assertEqual(result['runs'][0]['target_gpu_intervals'],1)
    def test_nano_requires_each_transformer_and_codec_group(self):
        for omit in (None,'LocalDecode','codec-7-0'):
            with self.subTest(omit=omit),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);report=self.fixture(root);report['family']='mossNano'
                report['runs'][0]['stage_calls']={'global/prefill':1,'global/decode':1,'local/main':1}
                posts=[]
                def pair(identifier,name,start,end,category):
                    for event,at in [('Begin',start),('End',end)]:
                        posts.append(dict(identifier=identifier,name=name,time=at,category=category,
                            subsystem='Glade',process='GladeBenchmark (123)',message='',**{'event-type':event}))
                pair('scope','TTS recording',0,1_000_000_000,'DeviceBenchmark')
                names=['GlobalPrefill','GlobalDecode','LocalDecode','codec-1-0','codec-3-0','codec-5-0','codec-7-0']
                for i,name in enumerate(names):
                    if name != omit:pair(name,name,i*100_000_000,i*100_000_000+90_000_000,
                        'MOSSCodec' if name.startswith('codec-') else 'MOSSNano')
                table(root/'signposts.xml',['identifier','name','time','category','subsystem','process','message','event-type'],posts)
                if omit:
                    with self.assertRaisesRegex(RuntimeError,'Trace'):analyze(root,report)
                else:
                    self.assertEqual(len(analyze(root,report)['runs'][0]['stages']),7)
    def test_scope_duration_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);report=self.fixture(root);report['runs'][0]['recording_scope_seconds']=3
            with self.assertRaisesRegex(RuntimeError,'disagrees'):analyze(root,report)


class TTSScopeTests(unittest.TestCase):
    def arguments(self,family='kokoro',extra=()):
        parser=argument_parser()
        values=parser.parse_args(['--device','fake-device','--family',family,'--model','Models/test',
            '--input','inputs/moon-text.txt','--output','unused',*extra])
        validate_arguments(parser,values)
        return values
    def report(self,values):
        return dict(benchmark_scope=benchmark_scope(values),input_kind='phonemes' if values.phonemes else 'text',
            native_control=values.backend_only,includes_chunk_planning=not values.backend_only,
            includes_text_frontend=not values.backend_only and not values.phonemes)
    def test_kokoro_and_paradee_default_to_full_text_session(self):
        for family in ('kokoro','paradee'):
            with self.subTest(family=family):
                values=self.arguments(family)
                flags=app_arguments(values,'result.json')
                self.assertEqual(benchmark_scope(values),'text-to-audio')
                self.assertEqual(values.memory,'resident')
                self.assertNotIn('--tts-phonemes',flags)
                self.assertNotIn('--tts-backend-only',flags)
                validate_report_scope(values,self.report(values))
    def test_backend_only_requires_explicit_phoneme_input(self):
        for family in ('kokoro','paradee'):
            with self.subTest(family=family),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):self.arguments(family,['--backend-only'])
            values=self.arguments(family,['--backend-only','--phonemes'])
            self.assertEqual(benchmark_scope(values),'backend-only')
            self.assertIn('--tts-backend-only',app_arguments(values,'result.json'))
            validate_report_scope(values,self.report(values))
    def test_phoneme_session_cannot_be_labeled_full_text_to_speech(self):
        values=self.arguments(extra=['--phonemes'])
        self.assertEqual(benchmark_scope(values),'phonemes-to-audio')
        report=self.report(values);report['benchmark_scope']='text-to-audio'
        with self.assertRaisesRegex(RuntimeError,'requested phonemes-to-audio'):validate_report_scope(values,report)
    def test_missing_or_excluded_frontend_is_rejected(self):
        values=self.arguments()
        for changed in ({'includes_text_frontend':False},{'includes_chunk_planning':False},{'native_control':True},{'benchmark_scope':'backend-only'}):
            with self.subTest(changed=changed):
                report=self.report(values);report.update(changed)
                with self.assertRaises(RuntimeError):validate_report_scope(values,report)
        with self.assertRaises(RuntimeError):validate_report_scope(values,{'native_control':False})
    def test_streaming_and_moss_cannot_bypass_common_session(self):
        for family,extra in [('kokoro',['--backend-only','--phonemes','--streaming']),('moss',['--backend-only']),('pocket',['--phonemes'])]:
            with self.subTest(family=family),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):self.arguments(family,extra)
        values=self.arguments(extra=['--streaming'])
        self.assertEqual(benchmark_scope(values),'text-to-audio')
        self.assertIn('--tts-streaming',app_arguments(values,'result.json'))
    def test_new_moss_families_use_common_session_and_reference_codes(self):
        for family in ('mossLocal','mossNano'):
            with self.subTest(family=family):
                values=self.arguments(family,['--voice-codes','voices/reference.json','--memory','phased'])
                flags=app_arguments(values,'result.json')
                self.assertEqual(flags[flags.index('--tts-family')+1],family)
                self.assertEqual(flags[flags.index('--tts-voice-codes')+1],'voices/reference.json')
                validate_report_scope(values,self.report(values))
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    self.arguments(family,['--backend-only'])
    def test_pocket_profile_and_voice_are_forwarded_to_phone(self):
        values=self.arguments('pocket',['--language','fr','--voice','estelle'])
        flags=app_arguments(values,'result.json')
        self.assertEqual(flags[flags.index('--tts-language')+1],'fr')
        self.assertEqual(flags[flags.index('--tts-voice')+1],'estelle')
        report=self.report(values)
        report.update(requested_language='fr',requested_voice='estelle',selected_language='fr',selected_voice='estelle')
        validate_report_scope(values,report)
    def test_pocket_silent_default_language_or_voice_is_rejected(self):
        values=self.arguments('pocket',['--language','en','--voice','anna'])
        correct=self.report(values)
        correct.update(requested_language='en',requested_voice='anna',selected_language='en',selected_voice='anna')
        for changed in ({'requested_language':None},{'requested_voice':None},{'selected_language':'fr'},{'selected_voice':'alba'}):
            with self.subTest(changed=changed):
                report=dict(correct);report.update(changed)
                with self.assertRaises(RuntimeError):validate_report_scope(values,report)

class MingTraceTests(unittest.TestCase):
    fixture = TTSTraceTests.fixture
    def test_ming_distinct_batch_entries_and_exact_coverage(self):
        for missing, extra in [(False,False),(True,False),(False,True)]:
            with self.subTest(missing=missing,extra=extra),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);report=self.fixture(root);report['family']='mingTTS'
                report['runs'][0]['stage_calls']={'language-0/decode_4':1,'flow/main_4':1,'aggregator/main_4':1,'codec-0/main':1}
                posts=[]
                def pair(id,name,message,start,category='MingTTS'):
                    for event,at in [('Begin',start),('End',start+50_000_000)]:
                        posts.append(dict(identifier=id,name=name,time=at,category=category,subsystem='Glade',
                            process='GladeBenchmark (123)',message=message,**{'event-type':event}))
                pair('scope','TTS recording','',0,'DeviceBenchmark');posts[-1]['time']=1_000_000_000
                pair('language','Transformer','language-0/decode_4',100_000_000)
                pair('flow','Flow sampler','main_4',200_000_000)
                if not missing:pair('aggregate','Audio aggregator','main_4',300_000_000)
                pair('codec','Transformer','codec-0/main',400_000_000)
                if extra:pair('extra','Flow sampler','main_2',500_000_000)
                table(root/'signposts.xml',['identifier','name','time','category','subsystem','process','message','event-type'],posts)
                if missing or extra:
                    with self.assertRaisesRegex(RuntimeError,'Ming synthesis'):analyze(root,report)
                else:
                    self.assertEqual(set(analyze(root,report)['runs'][0]['stages']),set(report['runs'][0]['stage_calls']))

if __name__=='__main__':unittest.main()
