import time

def show_progress(current, total, prefix="Progress", suffix="", decimals=1, length=50):
    """
    Simple progress bar for console output.
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (current / float(total)))
    filled_length = int(length * current // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='', flush=True)
    
    if current == total:
        print()  # New line when complete

def progress_counter(current, total, prefix="Processing"):
    """
    Simple counter with percentage.
    """
    percent = (current / total) * 100
    print(f"{prefix}: {current}/{total} ({percent:.1f}%)")
