import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
import os

def extract_fft_features(signal, sampling_rate, scaler=None):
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
    if scaler is None:
        scaler = StandardScaler()
        normalized_magnitude = scaler.fit_transform(magnitude.reshape(-1, 1)).flatten()
    else:
        normalized_magnitude = scaler.transform(magnitude.reshape(-1, 1)).flatten()

    return positive_freqs, normalized_magnitude, scaler

def load_data_from_folder(folder_path, scaler, expected_length):
    """
    Load all JSON files from a folder and extract FFT features.
    """
    features_list = []
    file_list = []

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.json'):
                file_path = os.path.join(root, file)
                file_list.append(file_path)
                with open(file_path, 'r') as f:
                    data = json.load(f)
                signal = np.array(data['data'])
                sampling_rate = float(data['samplingRate'])
                _, features, _ = extract_fft_features(signal, sampling_rate, scaler)

                # Pad or truncate to match expected length
                if len(features) < expected_length:
                    # Pad with zeros
                    features = np.pad(features, (0, expected_length - len(features)), 'constant')
                elif len(features) > expected_length:
                    # Truncate
                    features = features[:expected_length]

                features_list.append(features)
    return np.array(features_list), file_list

def build_autoencoder(input_dim, encoding_dim=32):
    """
    Build a deep autoencoder.
    """
    # Encoder
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(128, activation='relu')(input_layer)
    encoded = Dense(64, activation='relu')(encoded)
    encoded = Dense(encoding_dim, activation='relu')(encoded)

    # Decoder
    decoded = Dense(64, activation='relu')(encoded)
    decoded = Dense(128, activation='relu')(decoded)
    decoded = Dense(input_dim, activation='sigmoid')(decoded)

    # Autoencoder model
    autoencoder = Model(input_layer, decoded)
    encoder = Model(input_layer, encoded)

    # Compile
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

    return autoencoder, encoder

def train_autoencoder(normal_features, epochs=100, batch_size=32):
    """
    Train the autoencoder on normal data.
    """
    input_dim = normal_features.shape[1]
    autoencoder, encoder = build_autoencoder(input_dim)

    # Train - use validation_split only if more than 1 sample
    if normal_features.shape[0] > 1:
        history = autoencoder.fit(normal_features, normal_features,
                                  epochs=epochs,
                                  batch_size=batch_size,
                                  shuffle=True,
                                  validation_split=0.1,
                                  verbose=1)
    else:
        history = autoencoder.fit(normal_features, normal_features,
                                  epochs=epochs,
                                  batch_size=batch_size,
                                  shuffle=True,
                                  verbose=1)

    return autoencoder, encoder, history

def detect_anomalies(autoencoder, features, threshold_percentile=95):
    """
    Detect anomalies based on reconstruction error.
    """
    # Reconstruct
    reconstructed = autoencoder.predict(features)

    # Calculate MSE
    mse = np.mean(np.power(features - reconstructed, 2), axis=1)

    # Set threshold
    threshold = np.percentile(mse, threshold_percentile)

    # Anomalies
    anomalies = mse > threshold

    return mse, threshold, anomalies

# Main execution
if __name__ == "__main__":
    # Load normal data (assuming AGR-SENSORHF-0a588c9d1a.json is normal)
    with open('AGR-SENSORHF-0a588c9d1a.json', 'r') as f:
        data = json.load(f)
    signal = np.array(data['data'])
    sampling_rate = data['samplingRate']
    positive_freqs, normal_features, scaler = extract_fft_features(signal, sampling_rate)

    # Save scaler
    with open('fft_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    # Reshape for autoencoder (single sample to batch)
    normal_features = normal_features.reshape(1, -1)

    # Train autoencoder
    autoencoder, encoder, history = train_autoencoder(normal_features, epochs=200)

    # Save model
    autoencoder.save('autoencoder_model.h5')

    # Load test data from "First Set Files" folder
    test_features, file_list = load_data_from_folder('First Set Files', scaler, len(normal_features.flatten()))

    # Detect anomalies
    mse, threshold, anomalies = detect_anomalies(autoencoder, test_features)

    # Print results
    print(f"Anomaly threshold: {threshold}")
    print(f"Number of anomalies: {np.sum(anomalies)} out of {len(anomalies)}")

    # Visualization: Compare normal vs anomalous reconstruction
    plt.figure(figsize=(12, 6))

    # Normal reconstruction
    plt.subplot(1, 2, 1)
    reconstructed_normal = autoencoder.predict(normal_features)
    plt.plot(positive_freqs, normal_features.flatten(), label='Original')
    plt.plot(positive_freqs, reconstructed_normal.flatten(), label='Reconstructed')
    plt.title('Normal FFT Reconstruction')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Normalized Magnitude')
    plt.legend()
    plt.grid(True)

    # Anomalous reconstruction (if any)
    if np.sum(anomalies) > 0:
        anomalous_idx = np.where(anomalies)[0][0]  # First anomaly
        plt.subplot(1, 2, 2)
        reconstructed_anomalous = autoencoder.predict(test_features[anomalous_idx:anomalous_idx+1])
        plt.plot(positive_freqs, test_features[anomalous_idx], label='Original')
        plt.plot(positive_freqs, reconstructed_anomalous.flatten(), label='Reconstructed')
        plt.title('Anomalous FFT Reconstruction')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Normalized Magnitude')
        plt.legend()
        plt.grid(True)
    else:
        plt.subplot(1, 2, 2)
        plt.text(0.5, 0.5, 'No Anomalies Detected', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Anomalous FFT Reconstruction')

    plt.tight_layout()
    plt.savefig('anomaly_comparison.png')
    plt.show()

    # Parse file paths to extract folder, timestamp and fault type
    file_names = [os.path.basename(f) for f in file_list]
    folder_paths = [os.path.dirname(f) for f in file_list]
    timestamps = []
    fault_types = []
    ist_timestamps = []

    for fname in file_names:
        # Assuming format: fault_type-timestamp.json
        parts = fname.replace('.json', '').split('-')
        if len(parts) >= 2:
            fault_types.append('-'.join(parts[:-1]))
            timestamp_str = parts[-1]
            timestamps.append(timestamp_str)

            # Try to convert timestamp to IST (assuming it's a hex timestamp)
            try:
                # Convert hex to int (assuming Unix timestamp in seconds)
                unix_time = int(timestamp_str, 16)
                # Convert to datetime and then to IST
                dt_utc = pd.to_datetime(unix_time, unit='s', utc=True)
                dt_ist = dt_utc.tz_convert('Asia/Kolkata')
                ist_timestamps.append(dt_ist.strftime('%Y-%m-%d %H:%M:%S IST'))
            except (ValueError, OSError):
                ist_timestamps.append('Invalid Timestamp')
        else:
            fault_types.append('Unknown')
            timestamps.append('Unknown')
            ist_timestamps.append('Unknown')

    # Save results to CSV
    results_df = pd.DataFrame({
        'Folder Path': folder_paths,
        'File Name': file_names,
        'Timestamp': timestamps,
        'IST Timestamp': ist_timestamps,
        'Fault Type': fault_types,
        'Anomaly Present': anomalies,
        'Reconstruction Error': mse,
        'Threshold': threshold
    })
    results_df.to_csv('anomaly_detection_results.csv', index=False)
