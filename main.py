import os
import sys
import time
import config

# ==============================================================================
# SMART CLASSROOM -- INTERACTIVE LAUNCHER
# ==============================================================================
# Entry point for the project. Displays a professional ASCII menu and routes
# the user to detection, training, or file inference.

BANNER = """
================================================================================
  ____  __  __   _   ____  _____    ____ _        _     ____ ____  ____   ___
 / ___||  \\/  | / \\ |  _ \\|_   _|  / ___| |      / \\   / ___/ ___||  _ \\ / _ \\
 \\___ \\| |\\/| |/ _ \\| |_) | | |   | |   | |     / _ \\  \\___ \\___ \\| |_) | | | |
  ___) | |  | / ___ \\  _ <  | |   | |___| |___ / ___ \\  ___) |__) |  _ <| |_| |
 |____/|_|  |/_/   \\_\\_| \\_\\|_|    \\____|_____/_/   \\_\\|____/____/|_| \\_\\\\___/

         --- REAL-TIME CLASSROOM MONITORING & SCENE UNDERSTANDING ---
================================================================================
 [Python 3.x  |  YOLOv8 (Ultralytics)  |  OpenCV 4.x  |  CPU-Friendly]
================================================================================
"""


def main():
    # Import detection and training modules here (not at top) so that
    # heavy libraries (torch, ultralytics) only load when actually needed.
    import detect
    import train

    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        print(BANNER)

        # Show model status
        has_custom = (
            os.path.exists(os.path.join(config.MODELS_DIR, "best.pt")) or
            os.path.exists(os.path.join(config.BASE_DIR, "runs", "train",
                                        "yolo_classroom", "weights", "best.pt"))
        )
        if has_custom:
            print("  MODEL STATUS: \033[92mCUSTOM TRAINED WEIGHTS AVAILABLE\033[0m")
        else:
            print("  MODEL STATUS: \033[91mUSING PRETRAINED COCO (yolov8n.pt)\033[0m")
        print()

        print("  [1]  WEBCAM DETECTION  (real-time classroom monitoring)")
        print("  [2]  CUSTOM TRAINING   (transfer learning, 5 epochs, CPU)")
        print("  [3]  FILE INFERENCE    (image or video file)")
        print("  [4]  EXIT")
        print("\n" + "="*80)

        choice = input("  Select option (1-4): ").strip()

        # ── Option 1: Webcam ─────────────────────────────────────────────────
        if choice == "1":
            print("\n[INFO] Starting webcam... Press Q inside the window to quit.")
            time.sleep(0.5)
            detect.run_detection(source=0)

        # ── Option 2: Training ───────────────────────────────────────────────
        elif choice == "2":
            print("\n[INFO] This trains a custom model on CPU (≈2-5 min).")
            ok = input("  Continue? (y/n): ").strip().lower()
            if ok == 'y':
                train.run_training()
            input("\nPress Enter to return to menu...")

        # ── Option 3: File inference ─────────────────────────────────────────
        elif choice == "3":
            print("\n" + "-"*60)
            print("  FILE INFERENCE")
            print("  Supported: .jpg .png .bmp .mp4 .avi .mov")
            print("  TIP: drag & drop the file into this terminal")
            print("-"*60)
            path = input("  Enter file path: ").strip().strip('"').strip("'").strip()
            path = os.path.normpath(path)

            if not path:
                print("\033[91m  [ERROR] No path entered.\033[0m")
                input("  Press Enter...")
            elif not os.path.exists(path):
                print(f"\033[91m  [ERROR] File not found: {path}\033[0m")
                print("  TIP: try dragging the file into the terminal instead of typing.")
                input("  Press Enter...")
            else:
                print(f"\n[INFO] Opening: {os.path.basename(path)}")
                print("[INFO] Press Q inside the window to return.\n")
                detect.run_detection(source=path)

        # ── Option 4: Exit ───────────────────────────────────────────────────
        elif choice == "4":
            print("\n  Goodbye!")
            sys.exit(0)

        else:
            print("\033[91m  Invalid choice.\033[0m")
            time.sleep(1)


if __name__ == "__main__":
    main()
