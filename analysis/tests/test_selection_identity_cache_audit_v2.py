import unittest

from analysis.tests import test_selection_identity_cache_audit as contract

REPO = contract.REPO


class ColdIdentityAuditV2Tests(contract.ColdIdentityAuditTests):
    auditor = contract.load_auditor('audit-neural-selection-identity-cache-v2.py')

    def test_v2_changes_only_registered_workflow_and_auditor_keys(self):
        original = (REPO/'scripts/audit-neural-selection-identity-cache.py').read_bytes()
        expected = original.replace(b'scripts/audit-neural-selection-identity-cache.py',
                                    b'scripts/audit-neural-selection-identity-cache-v2.py')
        expected = expected.replace(b'scripts/generalization-selection-cache-execution.py',
                                    b'scripts/generalization-selection-cache-execution-v2.py')
        self.assertEqual((REPO/'scripts/audit-neural-selection-identity-cache-v2.py').read_bytes(), expected)


if __name__ == '__main__':
    unittest.main()
