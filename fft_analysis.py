import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler

def extract_fft_features(signal, sampling_rate):
    """
    Extract FFT features from time-domain signal.
    - Apply Hanning window
    - Compute FFT
    - Keep positive frequencies
    - Normalize amplitudes
    """
    # Apply Hanning window
    window = np.hanning(len(signal))
    windowed_signal = signal * window

    # Compute FFT
    fft_result = np.fft.fft(windowed_signal)
    frequencies = np.fft.fftfreq(len(signal), d=1/sampling_rate)

    # Get positive frequencies and magnitude
    positive_freqs = frequencies[:len(frequencies)//2]
    magnitude = np.abs(fft_result[:len(fft_result)//2])

    # Normalize amplitudes
    scaler = StandardScaler()
    normalized_magnitude = scaler.fit_transform(magnitude.reshape(-1, 1)).flatten()

    return positive_freqs, normalized_magnitude, scaler

# Load the JSON data
with open('AGR-SENSORHF-0a588c9d1a.json', 'r') as f:
    data = json.load(f)

# Extract the data array and sampling rate
signal = np.array(data['data'])
sampling_rate = data['samplingRate']

# Extract FFT features
positive_freqs, normalized_magnitude, scaler = extract_fft_features(signal, sampling_rate)

# Save to CSV
fft_df = pd.DataFrame({
    'Frequency (Hz)': positive_freqs,
    'Normalized Magnitude': normalized_magnitude
})
fft_df.to_csv('fft_features.csv', index=False)

# Plot and save as image
plt.figure(figsize=(10, 6))
plt.plot(positive_freqs, normalized_magnitude)
plt.title('Normalized FFT Frequency Spectrum')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Normalized Magnitude')
plt.grid(True)
plt.savefig('fft_spectrum.png')
plt.show()

# Save the scaler for later use
import pickle
with open('fft_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
