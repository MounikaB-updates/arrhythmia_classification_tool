"""
Enhanced ECG Analysis Page
- WFDB and CSV file support
- Multi-channel processing
- Preprocessing & R-peak detection
- Visualization for classification
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import tempfile
import shutil
from scipy.signal import butter, filtfilt, find_peaks

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(parent_dir)


# ============================================================================
# WFDB FILE PROCESSING
# ============================================================================

def parse_header_file_detailed(header_path):
    """Parse WFDB header file with detailed channel information."""
    try:
        with open(header_path, 'r') as f:
            lines = f.readlines()
        
        if len(lines) < 1:
            raise ValueError("Header file is empty or corrupted")
        
        # Parse first line
        first_line = lines[0].strip().split()
        if len(first_line) < 4:
            raise ValueError(f"Invalid header format. Expected at least 4 fields, got {len(first_line)}")
        
        record_name = first_line[0]
        num_channels = int(first_line[1])
        sampling_frequency = float(first_line[2])
        num_samples = int(first_line[3])
        
        # Parse channel information
        channel_info = []
        for i in range(1, min(len(lines), num_channels + 1)):
            parts = lines[i].strip().split()
            if len(parts) >= 3:
                file_name = parts[0]
                format_info = parts[1]
                gain = float(parts[2]) if len(parts) > 2 and parts[2] != '0' else 200.0
                baseline = int(parts[3]) if len(parts) > 3 else 0
                units = parts[4] if len(parts) > 4 else "mV"
                
                description = ' '.join(parts[8:]) if len(parts) > 8 else f"Channel_{i}"
                if not description.strip():
                    description = f"Channel_{i}"
                
                channel_info.append({
                    'file_name': file_name,
                    'format': format_info,
                    'gain': gain,
                    'baseline': baseline,
                    'units': units,
                    'description': description,
                    'channel_index': i-1
                })
        
        return sampling_frequency, num_channels, num_samples, channel_info
    
    except Exception as e:
        print(f"Error parsing header file: {e}")
        raise


def read_multichannel_dat_file(dat_file_path, num_channels, total_samples, channel_info):
    """Read multi-channel WFDB .dat file with proper format handling."""
    try:
        with open(dat_file_path, 'rb') as f:
            data = f.read()
        
        # Try little-endian format first (most common)
        try:
            raw_data = np.frombuffer(data, dtype=np.int16)
            expected_length = total_samples * num_channels
            
            if len(raw_data) >= expected_length:
                signal_data = raw_data[:expected_length].reshape(total_samples, num_channels)
            else:
                available_samples = len(raw_data) // num_channels
                signal_data = raw_data[:available_samples * num_channels].reshape(available_samples, num_channels)
            
            # Convert to physical units using gain and baseline
            physical_data = np.zeros_like(signal_data, dtype=np.float64)
            for ch in range(min(num_channels, signal_data.shape[1])):
                if ch < len(channel_info):
                    gain = channel_info[ch]['gain']
                    baseline = channel_info[ch]['baseline']
                    physical_data[:, ch] = (signal_data[:, ch] - baseline) / gain
                else:
                    physical_data[:, ch] = signal_data[:, ch] / 1000.0
            
            return physical_data
            
        except Exception as e:
            print(f"Little-endian parsing failed: {e}")
        
        # Try big-endian format
        try:
            raw_data = np.frombuffer(data, dtype='>i2')
            expected_length = total_samples * num_channels
            
            if len(raw_data) >= expected_length:
                signal_data = raw_data[:expected_length].reshape(total_samples, num_channels)
            else:
                available_samples = len(raw_data) // num_channels
                signal_data = raw_data[:available_samples * num_channels].reshape(available_samples, num_channels)
            
            # Convert to physical units
            physical_data = np.zeros_like(signal_data, dtype=np.float64)
            for ch in range(min(num_channels, signal_data.shape[1])):
                if ch < len(channel_info):
                    gain = channel_info[ch]['gain']
                    baseline = channel_info[ch]['baseline']
                    physical_data[:, ch] = (signal_data[:, ch] - baseline) / gain
                else:
                    physical_data[:, ch] = signal_data[:, ch] / 1000.0
            
            return physical_data
            
        except Exception as e:
            print(f"Big-endian parsing failed: {e}")
            raise
        
    except Exception as e:
        print(f"Error reading DAT file: {str(e)}")
        raise


def process_wfdb_to_csv_multichannel(uploaded_files, temp_dir):
    """Process uploaded WFDB files and convert to CSV format with all channels."""
    try:
        os.makedirs(temp_dir, exist_ok=True)
        
        # Save uploaded files
        file_map = {}
        for file in uploaded_files:
            if hasattr(file, 'name') and hasattr(file, 'getvalue'):
                base_name = os.path.splitext(file.name)[0]
                
                if file.name.lower().endswith('.dat'):
                    file_path = os.path.join(temp_dir, f"{base_name}.dat")
                    with open(file_path, 'wb') as f:
                        f.write(file.getvalue())
                    if base_name not in file_map:
                        file_map[base_name] = {}
                    file_map[base_name]['dat'] = file_path
                    
                elif file.name.lower().endswith('.hea'):
                    file_path = os.path.join(temp_dir, f"{base_name}.hea")
                    with open(file_path, 'wb') as f:
                        f.write(file.getvalue())
                    if base_name not in file_map:
                        file_map[base_name] = {}
                    file_map[base_name]['hea'] = file_path
        
        # Find a pair with both .dat and .hea
        for base_name, files in file_map.items():
            if 'dat' in files and 'hea' in files:
                try:
                    # Parse header
                    fs, num_channels, total_samples, channel_info = parse_header_file_detailed(files['hea'])
                    
                    # Read data
                    signal_data = read_multichannel_dat_file(files['dat'], num_channels, total_samples, channel_info)
                    
                    # Create time array
                    time = np.arange(signal_data.shape[0]) / fs
                    
                    # Create DataFrame
                    df = pd.DataFrame()
                    df['time'] = time
                    
                    for ch in range(num_channels):
                        if ch < len(channel_info):
                            channel_name = channel_info[ch]['description']
                            units = channel_info[ch]['units']
                            col_name = f"{channel_name}_{units}" if units else channel_name
                        else:
                            col_name = f"channel_{ch+1}"
                        df[col_name] = signal_data[:, ch]
                    
                    csv_data = df.to_csv(index=False)
                    csv_filename = f"{base_name}_all_{num_channels}_channels.csv"
                    
                    return time, signal_data, fs, csv_data, csv_filename, channel_info
                    
                except Exception as e:
                    print(f"Error reading record {base_name}: {str(e)}")
                    continue
        
        # If no match found
        error_msg = "Could not process WFDB files. Please ensure:\n"
        error_msg += "1. Both .dat and .hea files are uploaded\n"
        error_msg += "2. Files have matching base names\n"
        error_msg += "3. Files are valid WFDB format"
        raise ValueError(error_msg)
        
    except Exception as e:
        print(f"Error processing WFDB file: {str(e)}")
        return None, None, None, None, None, None


# ============================================================================
# SIGNAL PROCESSING
# ============================================================================

def preprocess_signal(signal, fs):
    """ECG preprocessing: bandpass filter + normalization"""
    try:
        # Bandpass filter (0.5-40 Hz)
        nyquist = fs / 2
        low = 0.5 / nyquist
        high = 40.0 / nyquist
        
        # Ensure valid frequency range
        low = max(0.01, min(low, 0.99))
        high = max(0.01, min(high, 0.99))
        if low >= high:
            low, high = 0.02, 0.4
        
        b, a = butter(3, [low, high], btype='band')
        filtered_signal = filtfilt(b, a, signal)
        
        # Normalize
        normalized = (filtered_signal - np.mean(filtered_signal)) / (np.std(filtered_signal) + 1e-8)
        
        return normalized
    except Exception as e:
        st.error(f"Preprocessing error: {e}")
        return signal


def detect_r_peaks(signal, fs):
    """Detect R-peaks in ECG signal"""
    try:
        # Adaptive R-peak detection
        signal_abs = np.abs(signal)
        threshold = np.percentile(signal_abs, 75)
        min_distance = int(0.6 * fs)  # Minimum 600ms between R peaks
        
        # Find R-peaks
        peaks, _ = find_peaks(
            signal,
            height=threshold,
            distance=min_distance,
            prominence=threshold * 0.2
        )
        
        # Quality check: filter by reasonable heart rate (30-150 BPM)
        if len(peaks) > 1:
            rr_intervals = np.diff(peaks) / fs
            valid_peaks = [peaks[0]]
            for i in range(1, len(peaks)):
                if 0.4 <= rr_intervals[i-1] <= 2.0:
                    valid_peaks.append(peaks[i])
            peaks = np.array(valid_peaks)
        
        return peaks
    except Exception as e:
        st.error(f"R-peak detection error: {e}")
        return np.array([])


# ============================================================================
# SYNTHETIC ECG GENERATOR
# ============================================================================

def generate_synthetic_ecg(duration=10, fs=360, heart_rate=75, num_channels=2):
    """Generate synthetic multi-channel ECG for testing"""
    time = np.linspace(0, duration, int(duration * fs))
    ecg = np.zeros_like(time)
    rr_interval = 60.0 / heart_rate
    
    # Add heartbeats
    current_time = 0.5
    while current_time < duration - 1.0:
        # R wave
        r_mask = (time >= current_time - 0.02) & (time <= current_time + 0.02)
        ecg[r_mask] += np.exp(-((time[r_mask] - current_time) / 0.01)**2)
        
        # P wave
        p_time = current_time - 0.15
        p_mask = (time >= p_time - 0.03) & (time <= p_time + 0.03)
        ecg[p_mask] += 0.2 * np.exp(-((time[p_mask] - p_time) / 0.02)**2)
        
        # T wave
        t_time = current_time + 0.25
        t_mask = (time >= t_time - 0.05) & (time <= t_time + 0.05)
        ecg[t_mask] += 0.3 * np.exp(-((time[t_mask] - t_time) / 0.04)**2)
        
        current_time += rr_interval
    
    # Add noise
    ecg += np.random.normal(0, 0.05, len(time))
    
    # Create multi-channel data
    signal_data = np.zeros((len(time), num_channels))
    lead_names = ['MLII', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'VX', 'VY']
    
    channel_info = []
    for ch in range(num_channels):
        amplitude = np.random.uniform(0.7, 1.3)
        phase_shift = np.random.uniform(-0.01, 0.01) * fs
        
        if phase_shift != 0:
            shifted_signal = np.interp(time, time + phase_shift/fs, ecg)
        else:
            shifted_signal = ecg.copy()
        
        signal_data[:, ch] = amplitude * shifted_signal
        signal_data[:, ch] += np.random.normal(0, 0.02, len(time))
        
        lead_name = lead_names[ch] if ch < len(lead_names) else f"CH{ch+1}"
        channel_info.append({
            'description': lead_name,
            'gain': 1000.0,
            'baseline': 0,
            'units': 'mV',
            'format': 16,
            'channel_index': ch
        })
    
    return time, signal_data, fs, channel_info


# ============================================================================
# MAIN STREAMLIT APPLICATION
# ============================================================================

def show():
    """Main analysis page with full WFDB support"""
    st.title("ECG Analysis & Preprocessing")
    
    # Top status banner
    st.markdown("---")
    if 'processed_signal' in st.session_state and 'r_peaks' in st.session_state:
        if st.session_state.processed_signal is not None and st.session_state.r_peaks is not None:
            num_peaks = len(st.session_state.r_peaks)
            st.success(f"✅ **Ready for Classification!** {num_peaks} R-peaks detected - Go to 'Arrhythmia Classification' page")
        else:
            st.info("🔄 Load ECG data and run preprocessing below")
    else:
        st.info("🔄 Load ECG data and run preprocessing below")
    st.markdown("---")
    
    # Initialize session state
    if 'ecg_data_mc' not in st.session_state:
        st.session_state.ecg_data_mc = None
    if 'channel_info' not in st.session_state:
        st.session_state.channel_info = None
    
    # Sidebar - Data Input
    with st.sidebar:
        st.header("📂 Data Input")
        
        input_option = st.radio(
            "Choose data source:",
            ["Generate Synthetic ECG", "Upload WFDB Files", "Upload CSV File"],
            help="Select how you want to load ECG data"
        )
        
        st.markdown("---")
        
        # Option 1: Synthetic ECG
        if input_option == "Generate Synthetic ECG":
            st.subheader("🎛️ Synthetic ECG Settings")
            
            duration = st.slider("Duration (seconds):", 5, 30, 10)
            heart_rate = st.slider("Heart Rate (BPM):", 50, 120, 75)
            num_channels = st.slider("Number of Channels:", 1, 12, 2)
            
            if st.button("🎛️ Generate ECG", type="primary", use_container_width=True):
                with st.spinner("Generating synthetic ECG..."):
                    time, signal_data, fs, channel_info = generate_synthetic_ecg(
                        duration=duration, 
                        fs=360, 
                        heart_rate=heart_rate,
                        num_channels=num_channels
                    )
                    st.session_state.ecg_data_mc = (time, signal_data, fs)
                    st.session_state.channel_info = channel_info
                    st.session_state.processed_signal = None
                    st.session_state.r_peaks = None
                    st.success(f"✅ Generated {num_channels}-channel ECG!")
                    st.rerun()
        
        # Option 2: WFDB Files
        elif input_option == "Upload WFDB Files":
            st.subheader("📂 Upload WFDB Files")
            st.info("Upload both .dat and .hea files with matching names")
            
            uploaded_files = st.file_uploader(
                "Select WFDB files (.dat + .hea)",
                type=['dat', 'hea'],
                accept_multiple_files=True,
                help="Upload both .dat and .hea files for multi-channel ECG data"
            )
            
            if uploaded_files and len(uploaded_files) >= 2:
                if st.button("📊 Load WFDB Data", type="primary", use_container_width=True):
                    with st.spinner("Loading multi-channel WFDB data..."):
                        temp_dir = tempfile.mkdtemp()
                        try:
                            result = process_wfdb_to_csv_multichannel(uploaded_files, temp_dir)
                            
                            if result[0] is not None:
                                time, signal_data, fs, csv_data, csv_filename, channel_info = result
                                
                                # Store in session state
                                st.session_state.ecg_data_mc = (time, signal_data, fs)
                                st.session_state.channel_info = channel_info
                                st.session_state.processed_signal = None
                                st.session_state.r_peaks = None
                                st.session_state.csv_data = csv_data
                                st.session_state.csv_filename = csv_filename
                                
                                st.success(f"✅ Loaded multi-channel ECG: {signal_data.shape}")
                                st.rerun()
                            else:
                                st.error("❌ Failed to load multi-channel data")
                        except Exception as e:
                            st.error(f"❌ Error loading WFDB files: {str(e)}")
                        finally:
                            try:
                                shutil.rmtree(temp_dir)
                            except:
                                pass
        
        # Option 3: CSV File
        else:  # Upload CSV
            st.subheader("📤 Upload CSV File")
            st.caption("CSV file with 'time' column and ECG channel(s)")
            
            uploaded_file = st.file_uploader(
                "Choose CSV file", 
                type=['csv'],
                help="Upload a CSV file with time and ECG signal columns"
            )
            
            if uploaded_file:
                if st.button("📊 Load CSV Data", type="primary", use_container_width=True):
                    try:
                        df = pd.read_csv(uploaded_file)
                        if 'time' in df.columns:
                            time = df['time'].values
                            ecg_cols = [col for col in df.columns if col != 'time']
                            signal_data = df[ecg_cols].values
                            fs = 1.0 / np.mean(np.diff(time)) if len(time) > 1 else 360
                            
                            # Create channel info
                            channel_info = []
                            for i, col in enumerate(ecg_cols):
                                channel_info.append({
                                    'description': col,
                                    'gain': 1000.0,
                                    'baseline': 0,
                                    'units': 'mV',
                                    'channel_index': i
                                })
                            
                            st.session_state.ecg_data_mc = (time, signal_data, fs)
                            st.session_state.channel_info = channel_info
                            st.session_state.processed_signal = None
                            st.session_state.r_peaks = None
                            st.success(f"✅ Loaded {signal_data.shape[1]} channel(s)!")
                            st.rerun()
                        else:
                            st.error("CSV must have 'time' column")
                    except Exception as e:
                        st.error(f"❌ Error loading file: {e}")
        
        # Data Status
        st.markdown("---")
        st.subheader("📊 Data Status")
        if 'ecg_data_mc' in st.session_state and st.session_state.ecg_data_mc is not None:
            time, signal_data, fs = st.session_state.ecg_data_mc
            st.success(f"✅ {signal_data.shape[1]}-Channel ECG Loaded")
            st.info(f"Duration: {len(time)/fs:.1f}s @ {fs}Hz")
            
            if 'processed_signal' in st.session_state and st.session_state.processed_signal is not None:
                st.success("✅ Preprocessing Done")
            else:
                st.warning("⏳ Preprocessing Pending")
            
            if 'r_peaks' in st.session_state and st.session_state.r_peaks is not None:
                st.success(f"✅ {len(st.session_state.r_peaks)} R-peaks Detected")
            else:
                st.warning("⏳ R-peak Detection Pending")
            
            # Download CSV if available
            if 'csv_data' in st.session_state:
                st.markdown("---")
                st.download_button(
                    label="📥 Download as CSV",
                    data=st.session_state.csv_data,
                    file_name=st.session_state.csv_filename,
                    mime="text/csv",
                    use_container_width=True
                )
        else:
            st.warning("⏳ No Data Loaded")
    
    # Main content
    if st.session_state.ecg_data_mc is None:
        st.info("👈 Please load ECG data from the sidebar to begin")
        
        # Show instructions
        st.markdown("---")
        st.subheader("📖 How to Use")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Option 1: Generate Test Data**
            1. Select "Generate Synthetic ECG"
            2. Adjust parameters
            3. Click "Generate ECG"
            """)
        
        with col2:
            st.markdown("""
            **Option 2: WFDB Files**
            1. Select "Upload WFDB Files"
            2. Upload .dat and .hea files
            3. Click "Load WFDB Data"
            """)
        
        with col3:
            st.markdown("""
            **Option 3: CSV File**
            1. Select "Upload CSV File"
            2. Upload CSV with 'time' column
            3. Click "Load CSV Data"
            """)
        
        st.markdown("---")
        st.subheader("📋 Supported Formats")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **WFDB Multi-Channel:**
            - Standard 12-Lead ECG
            - 15-Lead extended formats
            - Custom multi-channel recordings
            - Automatic channel recognition
            """)
        
        with col2:
            st.markdown("""
            **CSV Format:**
            - Must have 'time' column
            - One or more ECG channels
            - Comma-separated values
            - Sampling rate auto-detected
            """)
        
        return
    
    # Display loaded data
    time, signal_data, fs = st.session_state.ecg_data_mc
    channel_info = st.session_state.channel_info or []
    
    # Data Information
    st.subheader("📊 ECG Data Information")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("⏱️ Duration", f"{len(time)/fs:.1f} s")
    with col2:
        st.metric("📡 Sampling Rate", f"{int(fs)} Hz")
    with col3:
        num_ch = signal_data.shape[1] if signal_data.ndim > 1 else 1
        st.metric("📈 Channels", num_ch)
    with col4:
        st.metric("🔢 Samples", f"{len(time):,}")
    
    # Multi-Channel Visualization
    st.markdown("---")
    st.subheader("📈 Multi-Channel ECG Visualization")
    
    # Channel selection
    if signal_data.ndim > 1 and signal_data.shape[1] > 1:
        selected_channels = st.multiselect(
            "Select channels to display:",
            range(signal_data.shape[1]),
            default=[0] if signal_data.shape[1] > 0 else [],
            format_func=lambda x: f"Ch {x+1}: {channel_info[x]['description']}" if x < len(channel_info) else f"Channel {x+1}"
        )
    else:
        selected_channels = [0]
    
    # Time range controls
    col1, col2, col3 = st.columns(3)
    with col1:
        start_time = st.slider("Start time (s)", 0.0, float(len(time)/fs), 0.0)
    with col2:
        duration_display = st.slider("Display duration (s)", 1.0, min(30.0, len(time)/fs), 10.0)
    with col3:
        show_grid = st.checkbox("Show Grid", value=True)
    
    # Plot multi-channel signals
    if selected_channels:
        start_idx = int(start_time * fs)
        end_idx = min(len(time), start_idx + int(duration_display * fs))
        time_segment = time[start_idx:end_idx]
        
        fig, axes = plt.subplots(len(selected_channels), 1, 
                               figsize=(15, 3*len(selected_channels)), 
                               sharex=True)
        
        if len(selected_channels) == 1:
            axes = [axes]
        
        for i, ch in enumerate(selected_channels):
            if signal_data.ndim > 1:
                signal_segment = signal_data[start_idx:end_idx, ch]
            else:
                signal_segment = signal_data[start_idx:end_idx]
            
            axes[i].plot(time_segment, signal_segment, 'b-', linewidth=1.2)
            
            if ch < len(channel_info):
                label = f"Ch {ch+1}: {channel_info[ch]['description']}"
                units = channel_info[ch]['units']
            else:
                label = f"Channel {ch+1}"
                units = "mV"
            
            axes[i].set_ylabel(f"{label}\n({units})", fontsize=10)
            axes[i].grid(show_grid, alpha=0.3)
            axes[i].set_title(label, fontsize=11, fontweight='bold', loc='left')
        
        axes[-1].set_xlabel('Time (s)', fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)
    
    # ECG Processing Section
    st.markdown("---")
    st.subheader("🔬 ECG Preprocessing & R-Peak Detection")
    
    # Channel selection for analysis
    if signal_data.ndim > 1 and signal_data.shape[1] > 1:
        col1, col2 = st.columns([3, 1])
        with col1:
            analysis_channel = st.selectbox(
                "Select channel for analysis:",
                range(signal_data.shape[1]),
                format_func=lambda x: f"Ch {x+1}: {channel_info[x]['description']}" if x < len(channel_info) else f"Channel {x+1}",
                key="analysis_channel"
            )
        with col2:
            st.metric("Channel", analysis_channel + 1)
        
        analysis_signal = signal_data[:, analysis_channel]
    else:
        analysis_channel = 0
        analysis_signal = signal_data.squeeze() if signal_data.ndim > 1 else signal_data
    
    st.write("**Processing steps:**")
    st.caption("• Bandpass filtering (0.5-40 Hz)")
    st.caption("• Signal normalization (z-score)")
    st.caption("• R-peak detection with quality checks")
    st.caption("• Heart rate variability analysis")
    
    if st.button("🚀 Process ECG for Classification", type="primary", use_container_width=True):
        with st.spinner("Processing ECG signal..."):
            # Preprocess
            processed_signal = preprocess_signal(analysis_signal, fs)
            
            # Detect R-peaks
            r_peaks = detect_r_peaks(processed_signal, fs)
            
            if len(r_peaks) > 0:
                # Store for classification
                st.session_state.ecg_data = (time, signal_data, fs)
                st.session_state.processed_signal = processed_signal
                st.session_state.r_peaks = r_peaks
                st.session_state.stored_analysis_channel = analysis_channel  # Use different name to avoid conflict
                
                st.success(f"✅ Processing Complete! {len(r_peaks)} R-peaks detected")
                st.info("👉 **Next Step**: Extract beats below!")
                st.rerun()  # Rerun to show results section
            else:
                st.error("❌ No R-peaks detected. Please check your signal quality or try different data.")
    
    # Show processing results if available (OUTSIDE the button block to persist across reruns)
    if ('processed_signal' in st.session_state and st.session_state.processed_signal is not None and
        'r_peaks' in st.session_state and st.session_state.r_peaks is not None):
        
        # Get stored data
        processed_signal = st.session_state.processed_signal
        r_peaks = st.session_state.r_peaks
        analysis_channel = st.session_state.get('stored_analysis_channel', 0)
        
        # Get fs from ecg_data
        if 'ecg_data' in st.session_state:
            _, _, fs = st.session_state.ecg_data
        else:
            fs = 360  # Default fallback
        
        if signal_data.ndim > 1:
            analysis_signal = signal_data[:, analysis_channel]
        else:
            analysis_signal = signal_data.squeeze() if signal_data.ndim > 1 else signal_data
        
        # Heart Rate Metrics
        if len(r_peaks) > 1:
            rr_intervals = np.diff(r_peaks) / fs
            heart_rate = 60 / np.mean(rr_intervals)
            hr_variability = np.std(rr_intervals) * 1000
                    
            st.markdown("---")
            st.subheader("💓 Heart Rate Analysis")
                    
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("❤️ Heart Rate", f"{heart_rate:.1f} BPM")
            with col2:
                st.metric("📍 R-peaks", len(r_peaks))
            with col3:
                st.metric("📊 HRV (Std Dev)", f"{hr_variability:.1f} ms")
            with col4:
                signal_quality = "Good" if 50 <= heart_rate <= 120 else "Check"
                st.metric("✓ Quality", signal_quality)
                
                # Visualization
        st.markdown("---")
        st.subheader("📊 Processing Results")
                
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
                
                # Plot 1: Processed signal with R-peaks
        display_samples = min(len(time), int(15 * fs))
        time_display = time[:display_samples]
                
                # Plot on separate y-axes for better visibility
        ax1_raw = ax1
        ax1_processed = ax1.twinx()
                
        ax1_raw.plot(time_display, analysis_signal[:display_samples], 'lightblue', 
                alpha=0.7, label='Raw Signal', linewidth=1.5)
        ax1_processed.plot(time_display, processed_signal[:display_samples], 'darkblue', 
                linewidth=1.5, label='Processed Signal (normalized)')
                
                # Mark R-peaks on processed signal scale
        r_peaks_display = r_peaks[r_peaks < display_samples]
        if len(r_peaks_display) > 0:
            ax1_processed.scatter(time_display[r_peaks_display], 
                       processed_signal[r_peaks_display], 
                       c='red', s=100, zorder=5, label=f'R-peaks ({len(r_peaks_display)})')
                
                # Combine legends
        lines1, labels1 = ax1_raw.get_legend_handles_labels()
        lines2, labels2 = ax1_processed.get_legend_handles_labels()
        ax1_raw.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)
                
        ax1_raw.set_ylabel('Raw Amplitude (mV)', fontsize=11, color='lightblue')
        ax1_processed.set_ylabel('Normalized Amplitude (z-score)', fontsize=11, color='darkblue')
        ax1_raw.tick_params(axis='y', labelcolor='lightblue')
        ax1_processed.tick_params(axis='y', labelcolor='darkblue')
                
        if analysis_channel < len(channel_info):
            ch_name = channel_info[analysis_channel]['description']
        else:
            ch_name = f"Channel {analysis_channel+1}"
        ax1.set_title(f'Processed ECG with R-Peak Detection - {ch_name}', 
                    fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
                
                # Plot 2: RR intervals
        if len(r_peaks) > 1:
            rr_intervals = np.diff(r_peaks) / fs * 1000
            rr_times = r_peaks[1:] / fs
                    
            ax2.plot(rr_times, rr_intervals, 'ro-', markersize=6, linewidth=1.5)
            ax2.axhline(np.mean(rr_intervals), color='g', linestyle='--', 
                       label=f'Mean: {np.mean(rr_intervals):.1f} ms', linewidth=2)
            ax2.axhline(np.mean(rr_intervals) + np.std(rr_intervals), 
                       color='orange', linestyle=':', alpha=0.7, linewidth=2)
            ax2.axhline(np.mean(rr_intervals) - np.std(rr_intervals), 
                       color='orange', linestyle=':', alpha=0.7, linewidth=2)
                    
            ax2.set_xlabel('Time (s)', fontsize=11)
            ax2.set_ylabel('RR Interval (ms)', fontsize=11)
            ax2.set_title('Heart Rate Variability Analysis', fontsize=12, fontweight='bold')
            ax2.legend(loc='upper right', fontsize=10)
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'Insufficient R-peaks for RR analysis', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=14)
            ax2.set_title('Heart Rate Variability Analysis - Insufficient Data', 
                        fontsize=12, fontweight='bold')
                
        plt.tight_layout()
        st.pyplot(fig)
                
                # Classification Readiness
        st.markdown("---")
        st.subheader("🎯 Classification Readiness")
                
        if len(r_peaks) >= 5:
            st.success(f"✅ **Ready for arrhythmia classification!** {len(r_peaks)} beats detected.")
                    
                    # Beat extraction button
            st.write("**Extract beats for instant classification:**")
            if st.button("🎯 Extract Beats for Classification", type="primary", use_container_width=True, key="extract_beats_btn"):
                with st.spinner(f"Extracting {len(r_peaks)} beats..."):
                    # Get original signal_data from session state
                    if 'ecg_data' in st.session_state:
                        _, signal_data, fs = st.session_state.ecg_data
                    else:
                        st.error("❌ ECG data not found. Please process ECG first.")
                        st.stop()
                    
                    # Extract beats (window size = 180 samples, same as training)
                    window_size = 180
                    half_window = window_size // 2
                            
                    # Find valid peaks (not too close to signal edges)
                    valid_peaks = r_peaks[(r_peaks >= half_window) & (r_peaks < len(processed_signal) - half_window)]
                            
                    if len(valid_peaks) == 0:
                        st.error("❌ No valid beats to extract (signal too short)")
                    else:
                        # Check if we have multi-channel data
                        num_channels = signal_data.shape[1] if signal_data.ndim > 1 else 1
                        
                        if num_channels >= 2:
                            # Extract beats from both channels (MLII and V1)
                            st.info(f"📊 Extracting {len(valid_peaks)} beats from 2 channels...")
                            beats = np.zeros((len(valid_peaks), window_size, 2))
                            
                            # Process both channels
                            for ch in range(2):
                                if signal_data.ndim > 1:
                                    channel_signal = signal_data[:, ch]
                                else:
                                    channel_signal = signal_data
                                
                                # Preprocess this channel
                                ch_processed = preprocess_signal(channel_signal, fs)
                                
                                # Extract beats
                                for i, r_peak in enumerate(valid_peaks):
                                    beats[i, :, ch] = ch_processed[r_peak - half_window:r_peak + half_window]
                            
                            # Normalize each channel separately per beat
                            beats_norm = np.zeros_like(beats, dtype=np.float32)
                            for ch in range(2):
                                beats_ch = beats[:, :, ch]
                                beats_norm[:, :, ch] = (beats_ch - beats_ch.mean(axis=1, keepdims=True)) / (beats_ch.std(axis=1, keepdims=True) + 1e-8)
                        else:
                            # Single channel - duplicate to make 2 channels
                            st.warning("⚠️ Single channel detected - duplicating for dual-channel model")
                            beats = np.zeros((len(valid_peaks), window_size))
                            for i, r_peak in enumerate(valid_peaks):
                                beats[i] = processed_signal[r_peak - half_window:r_peak + half_window]
                            
                            # Normalize beats
                            beats_norm_1d = (beats - beats.mean(axis=1, keepdims=True)) / (beats.std(axis=1, keepdims=True) + 1e-8)
                            
                            # Duplicate to create 2 channels and convert to float32
                            beats_norm = np.stack([beats_norm_1d, beats_norm_1d], axis=-1).astype(np.float32)
                        
                        # Store in session state
                        st.session_state.extracted_beats = beats_norm
                        st.session_state.valid_r_peaks = valid_peaks
                        st.session_state.beat_time_array = time
                        st.session_state.beat_signal_array = processed_signal
                        
                        # Show shape confirmation
                        st.success(f"✅ Extracted {beats_norm.shape[0]} beats with shape {beats_norm.shape} (ready for model)")
                        st.session_state.beat_fs = fs
                                
                        st.success(f"✅ **{len(beats)} beats extracted!** Classification will be instant.")
                        st.info("💡 **Next steps:** Go to **'Arrhythmia Classification'** page - models will load and classify in seconds!")
                        st.rerun()
                    
                    # Show status of beat extraction
            if 'extracted_beats' in st.session_state and st.session_state.extracted_beats is not None:
                st.success(f"✅ **{len(st.session_state.extracted_beats)} beats** are ready for instant classification!")
            else:
                st.info("💡 **Next steps:** Click 'Extract Beats' above, then go to 'Arrhythmia Classification' page.")
                    
                    # Beat extraction preview
            with st.expander("Beat Extraction Preview"):
                window_size = 180
                sample_beats = []
                        
                for i, r_peak in enumerate(r_peaks[:3]):
                    start = r_peak - window_size // 2
                    end = r_peak + window_size // 2
                            
                    if start >= 0 and end <= len(processed_signal):
                        beat = processed_signal[start:end]
                        sample_beats.append(beat)
                        
                if sample_beats:
                    fig, axes = plt.subplots(1, len(sample_beats), figsize=(15, 4))
                    if len(sample_beats) == 1:
                        axes = [axes]
                            
                    for i, (beat, ax) in enumerate(zip(sample_beats, axes)):
                        beat_time = np.arange(len(beat)) / fs * 1000
                        ax.plot(beat_time, beat, 'b-', linewidth=2)
                        ax.set_title(f'Beat {i+1}', fontsize=11, fontweight='bold')
                        ax.set_xlabel('Time (ms)', fontsize=10)
                        ax.set_ylabel('Amplitude', fontsize=10)
                        ax.grid(True, alpha=0.3)
                            
                    plt.tight_layout()
                    st.pyplot(fig)
                            
                    st.caption(f"Sample beats extracted with {window_size} sample windows - ready for classification!")
                
        elif len(r_peaks) >= 2:
            st.warning(f"⚠️ Limited beats detected ({len(r_peaks)}). Classification possible but may be less reliable.")
        else:
            st.error("❌ Insufficient beats for reliable classification. Try different data or adjust parameters.")
    
    # Technical Information
    with st.expander("🔧 Technical Information"):
        st.subheader("Data Processing Details")
        
        if channel_info:
            st.write("**Channel Information:**")
            for i, ch_info in enumerate(channel_info):
                st.write(f"• Ch {i+1}: {ch_info['description']} "
                        f"(gain={ch_info['gain']}, baseline={ch_info['baseline']}, units={ch_info['units']})")
        
        st.write("**Signal Statistics:**")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"• Min value: {np.min(signal_data):.3f} mV")
            st.write(f"• Max value: {np.max(signal_data):.3f} mV")
        with col2:
            st.write(f"• Mean value: {np.mean(signal_data):.3f} mV")
            st.write(f"• Std deviation: {np.std(signal_data):.3f} mV")


if __name__ == "__main__":
    show()
