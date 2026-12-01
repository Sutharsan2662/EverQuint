"""Compatibility launcher for AptitudeIQ."""
import sys

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        from tests.smoke_test import self_test
        self_test()
    else:
        from frontend.app import main
        main()
