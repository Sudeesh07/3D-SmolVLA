import sys
import unittest


class TestPackage(unittest.TestCase):
    def test_import(self):
        import smolvla3d

        self.assertEqual(smolvla3d.__version__, "0.0.1")

    def test_python_version_supported(self):
        # smolvla3d env is 3.10, smolvla3d-vla env is 3.12
        self.assertGreaterEqual(sys.version_info[:2], (3, 10))


if __name__ == "__main__":
    unittest.main()
