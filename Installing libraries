"installing requirements"
import subprocess
import sys
import os

def install_requirements():

    requirements = "requirements.txt"

    if not os.path.exists(requirements):
        print("requirements.txt not found.")
        return False

    print("Installing required packages...\n")

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "pip"
        ]
    )

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            requirements
        ]
    )

    print("\nInstallation Complete")

    return True


if __name__ == "__main__":
    install_requirements()
