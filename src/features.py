from scipy.signal import welch
import numpy as np
import pandas as pd

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30)
}



def compute_band_powers(signal, sfreq):
    """
    Compute absolute and relative EEG band powers.

    Parameters
    ----------
    signal : 1D numpy array
        EEG signal from one channel and one epoch.
    sfreq : float
        Sampling frequency in Hz.

    Returns
    -------
    features : dict
        Absolute and relative power for delta, theta, alpha, beta.
    """

    freqs, psd = welch(
        signal,
        fs=sfreq,
        nperseg=len(signal)
    )

    # Convert V²/Hz → µV²/Hz
    psd_uv = psd * 1e12

    # Total power between 1 and 40 Hz
    total_mask = (freqs >= 1) & (freqs <= 40)

    total_power = np.trapezoid(
        psd_uv[total_mask],
        freqs[total_mask]
    )

    features = {}

    for band_name, (low, high) in BANDS.items():

        band_mask = (freqs >= low) & (freqs < high)

        band_power = np.trapezoid(
            psd_uv[band_mask],
            freqs[band_mask]
        )

        relative_power = band_power / total_power

        features[f"{band_name}_power"] = band_power
        features[f"{band_name}_relative"] = relative_power

    return features



def extract_epoch_features(epochs, subject_id="uploaded", condition_label=-1):
    """
    Extract spectral features from every epoch and selected EEG channel.

    Parameters
    ----------
    epochs : mne.Epochs
        Preprocessed EEG epochs.
    subject_id : str
        Identifier for the recording.
    condition_label : int
        Optional condition label.
        -1 is used for unlabeled uploaded recordings.

    Returns
    -------
    pd.DataFrame
        One row per epoch.
    """

    excluded_channels = ["Fp1.", "Fp2."]

    selected_channels = [
        ch for ch in epochs.ch_names
        if ch not in excluded_channels
    ]

    all_rows = []

    for epoch_idx, epoch_data in enumerate(epochs.get_data()):

        row = {
            "subject": subject_id,
            "condition": condition_label,
            "epoch": epoch_idx
        }

        for ch in selected_channels:

            ch_idx = epochs.ch_names.index(ch)

            signal = epoch_data[ch_idx]

            features = compute_band_powers(
                signal,
                sfreq=epochs.info["sfreq"]
            )

            for feature_name, value in features.items():
                row[f"{ch}_{feature_name}"] = value

        all_rows.append(row)

    return pd.DataFrame(all_rows)