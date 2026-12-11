import sys

from harrix.e2e_infer.drivers.__main__ import main


if __name__ == "__main__":
    # Launch scripts branch on this entry point's exit status. Calling main()
    # bare would discard the code the drivers compute, so a shard whose
    # episodes all crashed would report success to its scheduler.
    sys.exit(main())
