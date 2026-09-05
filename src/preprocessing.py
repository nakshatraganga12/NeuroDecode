import mne


def load_and_preprocess(filepath):
    """
    Load an EEG EDF file, apply a 1–40 Hz band-pass filter,
    and create 4-second non-overlapping epochs.

    Parameters
    ----------
    filepath : str
        Path to the EDF file.

    Returns
    -------
    epochs : mne.Epochs
        Preprocessed 4-second EEG epochs.
    """

    raw = mne.io.read_raw_edf(
        filepath,
        preload=True,
        verbose=False
    )

    # Band-pass filter: 1–40 Hz
    raw.filter(
        l_freq=1.0,
        h_freq=40.0,
        verbose=False
    )

    # Create non-overlapping 4-second events
    events = mne.make_fixed_length_events(
        raw,
        duration=4.0
    )

    # Create 4-second epochs
    epochs = mne.Epochs(
        raw,
        events,
        tmin=0,
        tmax=4.0 - 1 / raw.info["sfreq"],
        baseline=None,
        preload=True,
        verbose=False
    )

    return epochs