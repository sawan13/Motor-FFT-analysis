import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import signal
from scipy.stats import kurtosis, skew
import os
from sklearn.preprocessing import StandardScaler

def load_json_data(file_path):
    """Load sensor data from JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    signal_data = np.array(data['data'])
    sampling_rate = float(data['samplingRate'])
    return signal_data, sampling_rate

def extract_fft_features(signal, sampling_rate, freq_range=None):
    """
    Extract FFT features from time-domain signal.
    - Apply Hanning window
    - Compute FFT
    - Keep positive frequencies within specified range
    - Return magnitude spectrum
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

    # Filter by frequency range if specified
    if freq_range:
        min_freq, max_freq = freq_range
        mask = (positive_freqs >= min_freq) & (positive_freqs <= max_freq)
        positive_freqs = positive_freqs[mask]
        magnitude = magnitude[mask]

    return positive_freqs, magnitude

def compute_power_spectral_density(data, sampling_rate, freq_range=None):
    """Compute power spectral density using Welch's method."""
    frequencies, psd = signal.welch(data, fs=sampling_rate, nperseg=1024)

    if freq_range:
        min_freq, max_freq = freq_range
        mask = (frequencies >= min_freq) & (frequencies <= max_freq)
        frequencies = frequencies[mask]
        psd = psd[mask]

    return frequencies, psd

def extract_statistical_features(signal, sampling_rate):
    """Extract statistical features from the signal."""
    features = {}

    # Time domain features
    features['rms'] = np.sqrt(np.mean(signal**2))
    features['peak'] = np.max(np.abs(signal))
    features['crest_factor'] = features['peak'] / features['rms'] if features['rms'] != 0 else 0
    features['kurtosis'] = kurtosis(signal)
    features['skewness'] = skew(signal)
    features['mean'] = np.mean(signal)
    features['std'] = np.std(signal)

    # Frequency domain features (FFT magnitude)
    _, fft_magnitude = extract_fft_features(signal, sampling_rate)
    features['fft_mean'] = np.mean(fft_magnitude)
    features['fft_std'] = np.std(fft_magnitude)
    features['fft_peak'] = np.max(fft_magnitude)

    # Energy features
    features['total_energy'] = np.sum(signal**2)
    features['fft_energy'] = np.sum(fft_magnitude**2)

    return features

def compute_energy_distribution(signal, sampling_rate, freq_bands):
    """Compute energy distribution across frequency bands."""
    _, fft_magnitude = extract_fft_features(signal, sampling_rate)
    frequencies, _ = extract_fft_features(signal, sampling_rate)

    energy_distribution = {}
    total_energy = np.sum(fft_magnitude**2)

    for band_name, (min_freq, max_freq) in freq_bands.items():
        mask = (frequencies >= min_freq) & (frequencies <= max_freq)
        band_energy = np.sum(fft_magnitude[mask]**2)
        energy_distribution[f'{band_name}_energy'] = band_energy
        energy_distribution[f'{band_name}_ratio'] = band_energy / total_energy if total_energy != 0 else 0

    return energy_distribution

def load_data_files(folder_paths, label):
    """Load all JSON files from specified folders."""
    data_list = []
    for folder_path in folder_paths:
        if os.path.exists(folder_path):
            for root, dirs, files in os.walk(folder_path):
                for file in files:
                    if file.endswith('.json'):
                        file_path = os.path.join(root, file)
                        try:
                            signal_data, sampling_rate = load_json_data(file_path)
                            data_list.append({
                                'file_path': file_path,
                                'signal': signal_data,
                                'sampling_rate': sampling_rate,
                                'label': label
                            })
                        except Exception as e:
                            print(f"Error loading {file_path}: {e}")
    return data_list

def plot_comparison(healthy_data, anomalous_data, output_dir='comparison_plots'):
    """Generate comparison plots."""
    os.makedirs(output_dir, exist_ok=True)

    # Select first sample from each category for plotting
    healthy_sample = healthy_data[0] if healthy_data else None
    anomalous_sample = anomalous_data[0] if anomalous_data else None

    if not healthy_sample or not anomalous_sample:
        print("Insufficient data for plotting")
        return

    # Time domain comparison (first 100ms)
    plt.figure(figsize=(15, 10))

    # Time domain
    plt.subplot(2, 3, 1)
    time_axis = np.arange(len(healthy_sample['signal'])) / healthy_sample['sampling_rate']
    time_mask = time_axis <= 0.1  # 100ms
    plt.plot(time_axis[time_mask] * 1000, healthy_sample['signal'][time_mask], label='Healthy', alpha=0.7)
    plt.plot(time_axis[time_mask] * 1000, anomalous_sample['signal'][time_mask], label='Anomalous', alpha=0.7)
    plt.xlabel('Time (ms)')
    plt.ylabel('Amplitude')
    plt.title('Time Domain (100ms)')
    plt.legend()
    plt.grid(True)

    # FFT Spectrum (0-1000Hz)
    plt.subplot(2, 3, 2)
    freq_h, mag_h = extract_fft_features(healthy_sample['signal'], healthy_sample['sampling_rate'], (0, 1000))
    freq_a, mag_a = extract_fft_features(anomalous_sample['signal'], anomalous_sample['sampling_rate'], (0, 1000))
    plt.plot(freq_h, mag_h, label='Healthy', alpha=0.7)
    plt.plot(freq_a, mag_a, label='Anomalous', alpha=0.7)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.title('FFT Spectrum (0-1000Hz)')
    plt.legend()
    plt.grid(True)

    # Low Frequency FFT (0-200Hz)
    plt.subplot(2, 3, 3)
    freq_h_lf, mag_h_lf = extract_fft_features(healthy_sample['signal'], healthy_sample['sampling_rate'], (0, 200))
    freq_a_lf, mag_a_lf = extract_fft_features(anomalous_sample['signal'], anomalous_sample['sampling_rate'], (0, 200))
    plt.plot(freq_h_lf, mag_h_lf, label='Healthy', alpha=0.7)
    plt.plot(freq_a_lf, mag_a_lf, label='Anomalous', alpha=0.7)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.title('Low Frequency FFT (0-200Hz)')
    plt.legend()
    plt.grid(True)

    # Power Spectral Density
    plt.subplot(2, 3, 4)
    freq_psd_h, psd_h = compute_power_spectral_density(healthy_sample['signal'], healthy_sample['sampling_rate'], (0, 1000))
    freq_psd_a, psd_a = compute_power_spectral_density(anomalous_sample['signal'], anomalous_sample['sampling_rate'], (0, 1000))
    plt.semilogy(freq_psd_h, psd_h, label='Healthy', alpha=0.7)
    plt.semilogy(freq_psd_a, psd_a, label='Anomalous', alpha=0.7)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power Spectral Density')
    plt.title('Power Spectral Density (0-1000Hz)')
    plt.legend()
    plt.grid(True)

    # Energy Distribution
    plt.subplot(2, 3, 5)
    freq_bands = {
        'low': (0, 200),
        'mid': (200, 500),
        'high': (500, 1000)
    }

    energy_h = compute_energy_distribution(healthy_sample['signal'], healthy_sample['sampling_rate'], freq_bands)
    energy_a = compute_energy_distribution(anomalous_sample['signal'], anomalous_sample['sampling_rate'], freq_bands)

    bands = ['low', 'mid', 'high']
    energy_ratios_h = [energy_h[f'{band}_ratio'] for band in bands]
    energy_ratios_a = [energy_a[f'{band}_ratio'] for band in bands]

    x = np.arange(len(bands))
    width = 0.35
    plt.bar(x - width/2, energy_ratios_h, width, label='Healthy', alpha=0.7)
    plt.bar(x + width/2, energy_ratios_a, width, label='Anomalous', alpha=0.7)
    plt.xlabel('Frequency Band')
    plt.ylabel('Energy Ratio')
    plt.title('Energy Distribution')
    plt.xticks(x, bands)
    plt.legend()
    plt.grid(True, axis='y')

    # Feature Comparison
    plt.subplot(2, 3, 6)
    features_h = extract_statistical_features(healthy_sample['signal'], healthy_sample['sampling_rate'])
    features_a = extract_statistical_features(anomalous_sample['signal'], anomalous_sample['sampling_rate'])

    feature_names = ['rms', 'peak', 'kurtosis', 'skewness', 'fft_mean', 'fft_peak']
    values_h = [features_h[name] for name in feature_names]
    values_a = [features_a[name] for name in feature_names]

    x = np.arange(len(feature_names))
    width = 0.35
    plt.bar(x - width/2, values_h, width, label='Healthy', alpha=0.7)
    plt.bar(x + width/2, values_a, width, label='Anomalous', alpha=0.7)
    plt.xlabel('Features')
    plt.ylabel('Value')
    plt.title('Feature Comparison')
    plt.xticks(x, feature_names, rotation=45)
    plt.legend()
    plt.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/sensor_data_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main comparison function."""
    # Define data folders
    healthy_folders = [
        'extracted/AGR.361+GB01-N01/',
        '.'  # For AGR-SENSORHF-0a588c9d1a.json
    ]

    anomalous_folders = [
        'extracted/AGR.561+GB01-N01/',
        'First Set Files/'
    ]

    # Load data
    print("Loading healthy data...")
    healthy_data = load_data_files(healthy_folders, 'healthy')
    print(f"Loaded {len(healthy_data)} healthy samples")

    print("Loading anomalous data...")
    anomalous_data = load_data_files(anomalous_folders, 'anomalous')
    print(f"Loaded {len(anomalous_data)} anomalous samples")

    if not healthy_data or not anomalous_data:
        print("Insufficient data for comparison")
        return

    # Extract features for all samples
    all_features = []

    for data_list, label in [(healthy_data, 'healthy'), (anomalous_data, 'anomalous')]:
        for sample in data_list:
            features = extract_statistical_features(sample['signal'], sample['sampling_rate'])
            energy_dist = compute_energy_distribution(sample['signal'], sample['sampling_rate'],
                                                    {'low': (0, 200), 'mid': (200, 500), 'high': (500, 1000)})
            features.update(energy_dist)
            features['label'] = label
            features['file_path'] = sample['file_path']
            all_features.append(features)

    # Save features to CSV
    features_df = pd.DataFrame(all_features)
    features_df.to_csv('sensor_features_comparison.csv', index=False)

    # Generate comparison plots
    print("Generating comparison plots...")
    plot_comparison(healthy_data, anomalous_data)

    # Print summary statistics
    print("\nFeature Summary Statistics:")
    summary = features_df.groupby('label').agg({
        'rms': ['mean', 'std'],
        'peak': ['mean', 'std'],
        'kurtosis': ['mean', 'std'],
        'skewness': ['mean', 'std'],
        'fft_mean': ['mean', 'std'],
        'low_ratio': ['mean', 'std'],
        'mid_ratio': ['mean', 'std'],
        'high_ratio': ['mean', 'std']
    }).round(4)
    print(summary)

    print("\nComparison completed. Results saved to:")
    print("- sensor_features_comparison.csv")
    print("- comparison_plots/sensor_data_comparison.png")

if __name__ == "__main__":
    main()
