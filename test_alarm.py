import argparse
import platform
import time

try:
    import winsound
except ImportError:
    winsound = None


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone alarm sound test.")
    parser.add_argument("--frequency", type=int, default=2200, help="Beep frequency in Hz.")
    parser.add_argument("--duration-ms", type=int, default=400, help="Single beep duration in milliseconds.")
    parser.add_argument("--repeat", type=int, default=5, help="Number of beeps to play.")
    parser.add_argument("--gap-ms", type=int, default=150, help="Gap between beeps in milliseconds.")
    return parser.parse_args()


def main():
    args = parse_args()
    print(
        f"Testing alarm: frequency={args.frequency}Hz duration={args.duration_ms}ms repeat={args.repeat}",
        flush=True,
    )

    if winsound and platform.system() == "Windows":
        for index in range(args.repeat):
            print(f"Beep {index + 1}/{args.repeat}", flush=True)
            winsound.Beep(args.frequency, args.duration_ms)
            time.sleep(args.gap_ms / 1000.0)
    else:
        for index in range(args.repeat):
            print(f"Terminal bell {index + 1}/{args.repeat}", flush=True)
            print("\a", end="", flush=True)
            time.sleep((args.duration_ms + args.gap_ms) / 1000.0)

    print("Alarm test complete.", flush=True)


if __name__ == "__main__":
    main()
