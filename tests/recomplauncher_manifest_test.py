"""recomplauncher.json agrees with itself and with the installer's command line. Stdlib only.

Run: python tests/recomplauncher_manifest_test.py
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / 'recomplauncher.json').read_text(encoding='utf-8'))
CLI = (ROOT / 'installer' / 'cli.py').read_text(encoding='utf-8')
INI_LANGUAGES = re.search(r'^LANGUAGES = \(.*?\)', (ROOT / 'installer' / 'ini.py').read_text(encoding='utf-8'),
                          re.M | re.S).group(0)


class ManifestTest(unittest.TestCase):
    def test_prepare_arguments_only_use_declared_inputs(self):
        declared = {i['id'] for i in MANIFEST['inputs']}
        used = set(re.findall(r'\{input:([^}]+)\}', ' '.join(MANIFEST['prepare']['args'])))
        self.assertEqual(sorted(used - declared), [])

    def test_prepare_options_exist_in_the_installer_command_line(self):
        options = [a.split('=')[0] for a in MANIFEST['prepare']['args'] if a.startswith('--')]
        for option in options:
            self.assertIn(f"'{option}'", CLI, option)

    def test_every_optional_input_is_passed_in_its_own_argument(self):
        for item in MANIFEST['inputs']:
            if item.get('optional'):
                token = '{input:%s}' % item['id']
                self.assertIn(token, [a.split('=', 1)[-1] for a in MANIFEST['prepare']['args']], item['id'])

    def test_every_setting_has_its_default_among_the_choices(self):
        for setting in MANIFEST['settings']:
            first = setting['choices'][0]['set']
            self.assertEqual(set(setting['defaults']), set(first), setting['id'])
            values = [c['set'] for c in setting['choices']]
            self.assertIn(setting['defaults'], values, setting['id'])

    def test_every_setting_key_is_in_its_section_of_the_example_ini(self):
        # The launcher writes "section/key" under [section] of game/xc3.ini, which starts as xc3.ini.example.
        documented, section = set(), None
        for line in (ROOT / 'xc3.ini.example').read_text(encoding='utf-8').splitlines():
            m = re.match(r'^\s*\[(.+)\]\s*$', line)
            if m:
                section = m.group(1).strip()
            m = re.match(r'^\s*#\s*([a-z0-9_]+)\s*=', line)
            if m and section:
                documented.add(f'{section}/{m.group(1)}')
        for setting in MANIFEST['settings']:
            for choice in setting['choices']:
                for key in choice['set']:
                    self.assertIn(key, documented, setting['id'])

    def test_languages_are_codes_the_runtime_takes(self):
        # An empty value leaves lang unset (runtime/cfg.c), so the game follows the system locale.
        language = next(s for s in MANIFEST['settings'] if s['id'] == 'language')
        codes = [c['set']['language/lang'] for c in language['choices']]
        self.assertEqual(codes[0], '')
        for code in codes[1:]:
            self.assertIn(f"'{code}'", INI_LANGUAGES, code)


if __name__ == '__main__':
    unittest.main()
