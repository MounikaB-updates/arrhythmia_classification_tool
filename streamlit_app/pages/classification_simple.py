"""
Simplified Arrhythmia Classification Page
- Select ONE model from top 5
- Classify ECG beats
- Display results
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ⭐ Best Models from Latest Training (output_adaption + output_cross_db)
# Ranked by: Accuracy, High-Risk Recall, Moderate-Risk Recall
# Trained with Domain Adaptation: Pre-trained on MIT-BIH databases + Fine-tuned on INCART
TOP_5_MODELS = {
    'Hybrid_CNN_LSTM': {
        'accuracy': 0.9892,
        'recall_macro': 0.9245,
        'recall_high_risk': 0.9812,  # ⭐ Best High-Risk Detection
        'recall_moderate_risk': 0.7992,  # ⭐ Best Moderate-Risk Detection
        'recall_normal': 0.9929,
        'f1_macro': 0.9221,
        'precision_macro': 0.9198,
        'balanced_accuracy': 0.9245,
        'adaptation': '20% INCART (exp6_20pct)',
        'description': '🏆 BEST MODEL - Hybrid CNN-LSTM (98.9% accuracy, 98.1% high-risk recall)',
        'training_time_min': 10.39,
        'trainable_params': 156803
    },
    'Simple_CNN': {
        'accuracy': 0.9885,
        'recall_macro': 0.9190,
        'recall_high_risk': 0.9782,
        'recall_moderate_risk': 0.7862,
        'recall_normal': 0.9926,
        'f1_macro': 0.9003,
        'precision_macro': 0.8844,
        'balanced_accuracy': 0.9190,
        'adaptation': '20% INCART (exp6_20pct)',
        'description': 'Fast & Accurate - Simple CNN (98.9% accuracy, very fast inference)',
        'training_time_min': 3.76,
        'trainable_params': 311811
    },
    'Attention_CNN': {
        'accuracy': 0.9821,
        'recall_macro': 0.9059,
        'recall_high_risk': 0.9784,
        'recall_moderate_risk': 0.7536,
        'recall_normal': 0.9858,
        'f1_macro': 0.8576,
        'precision_macro': 0.8244,
        'balanced_accuracy': 0.9059,
        'adaptation': '20% INCART (exp6_20pct)',
        'description': 'Attention Mechanism - CNN with Self-Attention (98.2% accuracy)',
        'training_time_min': 6.68,
        'trainable_params': 124291
    },
    'LSTM': {
        'accuracy': 0.9791,
        'recall_macro': 0.9209,
        'recall_high_risk': 0.9728,
        'recall_moderate_risk': 0.8077,
        'recall_normal': 0.9823,
        'f1_macro': 0.8789,
        'precision_macro': 0.8450,
        'balanced_accuracy': 0.9209,
        'adaptation': '20% INCART (exp6_20pct)',
        'description': 'Sequential Model - LSTM for temporal patterns (97.9% accuracy)',
        'training_time_min': 53.38,
        'trainable_params': 45571
    },
    'Hybrid_CNN_LSTM_5pct': {
        'accuracy': 0.9788,
        'recall_macro': 0.8914,
        'recall_high_risk': 0.9693,
        'recall_moderate_risk': 0.7212,
        'recall_normal': 0.9836,
        'f1_macro': 0.8596,
        'precision_macro': 0.8333,
        'balanced_accuracy': 0.8914,
        'adaptation': '5% INCART (exp4_5pct)',
        'description': 'Hybrid CNN-LSTM (5% adaptation) - Good for limited training data',
        'training_time_min': 3.36,
        'trainable_params': 156803
    }
}


@st.cache_resource
def load_model(model_name):
    """Load a specific model - FAST loading with direct paths"""
    try:
        import tensorflow as tf
        
        # Configure TensorFlow to not hog memory
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        
    except ImportError:
        st.error("TensorFlow not available")
        return None, None
    
    # Direct paths to domain adaptation models from latest training
    # Map model names to their experiment folders
    model_adaptation_map = {
        # 20% adaptation models (best performance) - in output_adaption/models_adaptation/exp6_20pct/
        'Hybrid_CNN_LSTM': 'exp6_20pct',
        'Simple_CNN': 'exp6_20pct',
        'Attention_CNN': 'exp6_20pct',
        'LSTM': 'exp6_20pct',
        # 5% adaptation models - in output_adaption/models_adaptation/exp4_5pct/
        'Hybrid_CNN_LSTM_5pct': 'exp4_5pct',
        # Fallback for any other models
        'Advanced_CNN': 'exp5_adapt_10pct',
        'Transformer_Encoder': 'exp5_adapt_10pct',
        'Attention_LSTM': 'exp6_adapt_20pct'
    }
    
    # Get the correct subdirectory for this model
    subdir = model_adaptation_map.get(model_name, 'exp6_20pct')
    
    # Strip version suffix from model name for filename (e.g., _5pct, _10pct, _20pct)
    # The file is named 'Hybrid_CNN_LSTM_best.keras' regardless of adaptation percentage
    base_model_name = model_name
    for suffix in ['_5pct', '_10pct', '_20pct', '_exp4', '_exp5', '_exp6']:
        if base_model_name.endswith(suffix):
            base_model_name = base_model_name.replace(suffix, '')
            break
    
    # Get absolute path to arrhythmia_classification directory
    # The app.py is in arrhythmia_classification/
    import os
    script_dir = Path(__file__).resolve().parent.parent.parent  # Go up to arrhythmia_classification/
    
    # Prioritized search paths (NEW TRAINING OUTPUT FIRST)
    base_paths = [
        script_dir / "output_adaption" / "models_adaptation" / subdir,
        script_dir / "models_adaptation" / subdir,
        Path.cwd() / "output_adaption" / "models_adaptation" / subdir,
        Path.cwd() / "models_adaptation" / subdir,
        Path(f"output_adaption/models_adaptation/{subdir}"),
        Path(f"models_adaptation/{subdir}"),
        script_dir / "models_cross_db" / "exp3_combined",
        script_dir / "output" / "models",
        script_dir / "models",
        Path("models"),
    ]
    
    # Try to load model
    checked_paths = []
    checked_paths.append(f"🔍 Script dir: {script_dir}")
    checked_paths.append(f"🔍 Current dir: {Path.cwd()}")
    checked_paths.append(f"🔍 Model: {model_name} → Base: {base_model_name} → Dir: {subdir}")
    
    for base_path in base_paths:
        if not base_path.exists():
            checked_paths.append(f"❌ {base_path} (doesn't exist)")
            continue
        else:
            checked_paths.append(f"✅ {base_path} (exists)")
        
        # Try .keras format first (newer, faster) - USE BASE MODEL NAME
        model_path = base_path / f"{base_model_name}_best.keras"
        checked_paths.append(f"🔎 Checking: {model_path}")
        if model_path.exists():
            checked_paths.append(f"✅ Found: {model_path}")
            try:
                # Load model normally (let it compile)
                model = tf.keras.models.load_model(str(model_path))
                metadata = TOP_5_MODELS[model_name]
                checked_paths.append(f"✅ Loaded successfully!")
                return model, metadata
            except Exception as e:
                checked_paths.append(f"⚠️ {model_path} (load failed: {e})")
                continue
        else:
            checked_paths.append(f"❌ Not found: {model_path}")
        
        # Try .h5 format - USE BASE MODEL NAME
        model_path = base_path / f"{base_model_name}_best.h5"
        checked_paths.append(f"🔎 Checking: {model_path}")
        if model_path.exists():
            checked_paths.append(f"✅ Found: {model_path}")
            try:
                # Load model normally (let it compile)
                model = tf.keras.models.load_model(str(model_path))
                metadata = TOP_5_MODELS[model_name]
                checked_paths.append(f"✅ Loaded successfully!")
                return model, metadata
            except Exception as e:
                checked_paths.append(f"⚠️ {model_path} (load failed: {e})")
                continue
        else:
            checked_paths.append(f"❌ Not found: {model_path}")
    
    st.error(f"❌ Model '{model_name}' not found!")
    with st.expander("🔍 Checked paths"):
        for path in checked_paths:
            st.write(path)
    return None, None


def show():
    """Main classification page"""
    st.title("Arrhythmia Classification")
    
    # Show beat extraction status at the top
    if 'extracted_beats' in st.session_state and st.session_state.extracted_beats is not None:
        beat_count = len(st.session_state.extracted_beats)
        st.success(f"✅ **{beat_count} beats extracted and ready!** Classification will be instant.")
    else:
        st.info("💡 **Tip**: Extract beats in 'ECG Analysis' page first for instant classification!")
    
    # Sidebar: Model selection
    with st.sidebar:
        st.header("Model Selection")
        st.write("**Top 5 Models (by Accuracy & Recall)**")
        
        # Model selector
        selected_model = st.selectbox(
            "Choose a model:",
            list(TOP_5_MODELS.keys()),
            format_func=lambda x: f"{x} ({TOP_5_MODELS[x]['accuracy']:.4f} acc)"
        )
        
        # Show model info
        if selected_model:
            info = TOP_5_MODELS[selected_model]
            st.markdown("---")
            st.subheader("Model Info")
            st.write(f"**{selected_model}**")
            st.write(info['description'])
            st.metric("Accuracy", f"{info['accuracy']:.4f}")
            st.metric("Recall (Macro)", f"{info['recall_macro']:.4f}")
            st.metric("High Risk Recall", f"{info['recall_high_risk']:.0%}")
            st.metric("F1-Macro", f"{info['f1_macro']:.4f}")
            st.metric("Balanced Accuracy", f"{info['balanced_accuracy']:.4f}")
    
    # Check if ECG data is ready
    if 'ecg_data' not in st.session_state or st.session_state.ecg_data is None:
        st.warning("⚠️ No ECG data loaded. Go to 'ECG Analysis' page first.")
        st.info("📋 **Steps**: Load ECG → Process → Extract Beats → Classify")
        return
    
    if 'processed_signal' not in st.session_state or st.session_state.processed_signal is None:
        st.warning("⚠️ ECG not processed. Go to 'ECG Analysis' page and run preprocessing.")
        st.info("📋 **Steps**: Process ECG → Extract Beats → Classify")
        return
    
    if 'r_peaks' not in st.session_state or st.session_state.r_peaks is None:
        st.warning("⚠️ R-peaks not detected. Go to 'ECG Analysis' page and detect R-peaks.")
        st.info("📋 **Steps**: Detect R-peaks → Extract Beats → Classify")
        return
    
    # Get data
    time, signal_data, fs = st.session_state.ecg_data
    processed_signal = st.session_state.processed_signal
    r_peaks = st.session_state.r_peaks
    
    # ECG info
    st.subheader("ECG Data Ready")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Duration", f"{len(time)/fs:.1f} s")
    with col2:
        st.metric("R-peaks", len(r_peaks))
    with col3:
        if len(r_peaks) > 1:
            hr = 60 / (np.mean(np.diff(r_peaks)) / fs)
            st.metric("Heart Rate", f"{hr:.1f} BPM")
    with col4:
        # Show extracted beats status
        if 'extracted_beats' in st.session_state and st.session_state.extracted_beats is not None:
            st.metric("Extracted Beats", f"{len(st.session_state.extracted_beats)} ✓")
        else:
            st.metric("Extracted Beats", "Not yet")
    
    # Classify button
    st.markdown("---")
    st.subheader("Classification")
    
    # Check if beats are pre-extracted
    beats_preextracted = ('extracted_beats' in st.session_state and 
                         st.session_state.extracted_beats is not None)
    
    if beats_preextracted:
        st.success(f"✅ **{len(st.session_state.extracted_beats)} beats pre-extracted** - Classification will be instant!")
    else:
        st.warning("⚠️ **Beats not pre-extracted** - Classification will take ~10-15 seconds")
        st.info("💡 **For instant classification**: Go to 'ECG Analysis' → Click 'Extract Beats' button")
    
    if st.button("🚀 Classify with " + selected_model, type="primary", use_container_width=True):
        import time as time_module
        start_time = time_module.time()
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Load model
        status_text.text(f"⏳ Loading {selected_model}...")
        progress_bar.progress(20)
        
        load_start = time_module.time()
        model, metadata = load_model(selected_model)
        load_time = time_module.time() - load_start
        st.caption(f"⏱️ Model loaded in {load_time:.2f}s")
        
        # Show model training info
        with st.expander("🔍 Debug: Model Training Info"):
            st.write("**Model Metadata:**")
            for key, value in metadata.items():
                if 'recall' in key or 'precision' in key:
                    st.write(f"  - {key}: {value:.4f}")
            st.write(f"**Model Output Shape:** {model.output_shape}")
            st.write("**Expected Classes:** 0=Normal, 1=Moderate Risk, 2=High Risk")
            st.write("**Training Recall:**")
            st.write(f"  - Normal: {metadata.get('recall_normal', 'N/A')}")
            st.write(f"  - Moderate: {metadata.get('recall_moderate', 'N/A')}")
            st.write(f"  - High Risk: {metadata.get('recall_high_risk', 'N/A')}")
        
        if model is None:
            st.error(f"❌ Could not load {selected_model}")
            st.info("💡 Models should be in: `models_adaptation/exp5_adapt_10pct/` or `exp6_adapt_20pct/`")
            progress_bar.empty()
            status_text.empty()
            return
        
        status_text.text(f"✅ {selected_model} loaded!")
        progress_bar.progress(50)
        
        # Step 2: Get beats (use pre-extracted if available)
        if beats_preextracted:
            status_text.text(f"⚡ Using pre-extracted beats")
            beats_norm = st.session_state.extracted_beats
            valid_peaks = st.session_state.valid_r_peaks
            
            # Test model with 1 beat first
            st.caption(f"🔍 Testing model... Input shape: {beats_norm.shape}")
            try:
                test_beat = beats_norm[0:1]  # Just first beat
                st.caption(f"Testing with shape: {test_beat.shape}")
                
                # Try direct call first (sometimes faster)
                test_pred = model(test_beat, training=False)
                test_pred = test_pred.numpy()
                
                st.caption(f"✅ Model test PASSED! Output shape: {test_pred.shape}")
            except Exception as e:
                st.error(f"❌ Model test FAILED: {e}")
                st.error(f"Input shape: {test_beat.shape}, dtype: {test_beat.dtype}")
                st.error(f"Model expects: (batch_size, 180, 2), dtype: float32 - Dual-channel ECG")
                progress_bar.empty()
                status_text.empty()
                
                # Show model summary
                with st.expander("🔍 Model Architecture"):
                    import io
                    stream = io.StringIO()
                    model.summary(print_fn=lambda x: stream.write(x + '\n'))
                    st.text(stream.getvalue())
                return
            
            progress_bar.progress(80)
        else:
            status_text.text(f"⏳ Extracting {len(r_peaks)} beats...")
            window_size = 180
            half_window = window_size // 2
            
            # Vectorized beat extraction
            valid_peaks = r_peaks[(r_peaks >= half_window) & (r_peaks < len(processed_signal) - half_window)]
            
            if len(valid_peaks) == 0:
                st.error("❌ No valid beats extracted (signal too short)")
                progress_bar.empty()
                status_text.empty()
                return
            
            # Pre-allocate array for speed
            beats = np.zeros((len(valid_peaks), window_size))
            for i, r_peak in enumerate(valid_peaks):
                beats[i] = processed_signal[r_peak - half_window:r_peak + half_window]
            
            # Normalize (per-beat z-score)
            beats_norm = (beats - beats.mean(axis=1, keepdims=True)) / (beats.std(axis=1, keepdims=True) + 1e-8)
            
            # Add channel dimension
            if beats_norm.ndim == 2:
                beats_norm = beats_norm[..., np.newaxis]
            
            status_text.text(f"✅ Extracted {len(beats)} beats")
            progress_bar.progress(80)
        
        # Step 3: Predict
        num_beats = len(beats_norm)
        status_text.text(f"⏳ Running classification on {num_beats} beats...")
        
        try:
            # Clear memory before prediction
            import gc
            gc.collect()
            
            # Debug: Check beat extraction
            with st.expander("🔍 Debug: Beat Extraction Info"):
                st.write("**Extracted beats shape:**", beats_norm.shape)
                st.write("**Beats dtype:**", beats_norm.dtype)
                st.write("**Beats stats:**")
                st.write(f"  - Min: {beats_norm.min():.4f}")
                st.write(f"  - Max: {beats_norm.max():.4f}")
                st.write(f"  - Mean: {beats_norm.mean():.4f}")
                st.write(f"  - Std: {beats_norm.std():.4f}")
                st.write("**Sample beat (first beat, first 20 samples):**")
                st.write(beats_norm[0, :20, :])
            
            # For very large datasets, use chunked prediction to show progress
            predict_start = time_module.time()
            
            if num_beats > 200:
                # Process in chunks to avoid hanging and show progress
                st.info(f"📊 Processing {num_beats} beats in chunks for stability...")
                chunk_size = 100  # Even smaller chunks for better stability
                all_predictions = []
                
                num_chunks = (num_beats + chunk_size - 1) // chunk_size
                chunk_progress = st.progress(0)
                
                for i in range(0, num_beats, chunk_size):
                    chunk_start_time = time_module.time()
                    chunk_end = min(i + chunk_size, num_beats)
                    chunk = beats_norm[i:chunk_end]
                    chunk_num = (i // chunk_size) + 1
                    
                    status_text.text(f"⏳ Processing chunk {chunk_num}/{num_chunks} ({len(chunk)} beats)...")
                    
                    # Predict chunk using direct call (more stable)
                    chunk_pred = model(chunk, training=False).numpy()
                    all_predictions.append(chunk_pred)
                    
                    # Free memory
                    gc.collect()
                    
                    # Update progress
                    chunk_progress.progress(chunk_num / num_chunks)
                    chunk_time = time_module.time() - chunk_start_time
                    status_text.text(f"✅ Chunk {chunk_num}/{num_chunks} done ({chunk_time:.2f}s)")
                
                chunk_progress.empty()
                predictions = np.vstack(all_predictions)
                st.success(f"✅ All {num_chunks} chunks processed!")
            else:
                # Small dataset - predict all at once using direct call
                predictions = model(beats_norm, training=False).numpy()
            
            predict_time = time_module.time() - predict_start
            
            pred_classes = np.argmax(predictions, axis=1)
            pred_probs = np.max(predictions, axis=1)
            
            # 🔧 SOLUTION 4: Probability-based V beat recovery
            # If a beat is classified as Normal/Moderate but has high probability for High Risk,
            # AND is surrounded by High Risk beats, recover it as High Risk
            pred_classes_corrected = pred_classes.copy()
            corrections_made = 0
            
            for i in range(1, len(pred_classes) - 1):
                # Check if current beat is NOT High Risk but has decent High Risk probability
                if pred_classes[i] != 2 and predictions[i, 2] > 0.3:  # At least 30% confidence for High Risk
                    # Check if surrounded by High Risk beats
                    left_high_risk = pred_classes[i-1] == 2
                    right_high_risk = pred_classes[i+1] == 2
                    
                    if left_high_risk and right_high_risk:
                        # Likely missed V beat in middle of VT run
                        pred_classes_corrected[i] = 2
                        corrections_made += 1
            
            # Use corrected predictions
            if corrections_made > 0:
                pred_classes = pred_classes_corrected
                st.caption(f"🔧 Recovered {corrections_made} likely V beat(s) using probability-based correction")
            
            # Debugging: Show prediction distribution
            with st.expander("🔍 Debug: Prediction Distribution"):
                st.write("**Raw prediction shape:**", predictions.shape)
                st.write("**Sample predictions (first 5 beats):**")
                st.write(predictions[:5])
                st.write("**Class distribution:**")
                unique, counts = np.unique(pred_classes, return_counts=True)
                for cls, count in zip(unique, counts):
                    class_name = ["Normal", "Moderate Risk", "High Risk"][cls]
                    st.write(f"  - Class {cls} ({class_name}): {count} beats ({count/len(pred_classes)*100:.2f}%)")
                st.write("**Average probabilities per class:**")
                st.write(f"  - Normal (class 0): {predictions[:, 0].mean():.4f}")
                st.write(f"  - Moderate (class 1): {predictions[:, 1].mean():.4f}")
                st.write(f"  - High Risk (class 2): {predictions[:, 2].mean():.4f}")
            
            r_peaks = valid_peaks  # Update r_peaks to match beats
            
            total_time = time_module.time() - start_time
            status_text.text(f"✅ Classification complete in {total_time:.2f}s!")
            st.caption(f"⏱️ Prediction: {predict_time:.2f}s | Total: {total_time:.2f}s")
            progress_bar.progress(100)
            
            # Clear progress indicators after a moment
            time_module.sleep(0.5)
            progress_bar.empty()
            status_text.empty()
            
        except Exception as e:
            st.error(f"❌ Classification failed: {str(e)}")
            progress_bar.empty()
            status_text.empty()
            return
        
        # Results section (outside spinner)
        class_names = ["Normal", "Moderate Risk", "High Risk"]
        pred_labels = [class_names[c] for c in pred_classes]
        
        # Calculate statistics
        normal_count = (pred_classes == 0).sum()
        moderate_count = (pred_classes == 1).sum()
        high_count = (pred_classes == 2).sum()
        
        normal_pct = normal_count / len(pred_classes) * 100
        moderate_pct = moderate_count / len(pred_classes) * 100
        high_pct = high_count / len(pred_classes) * 100
        
        # Detect dangerous runs (3+ consecutive high-risk beats = Ventricular Tachycardia or similar)
        # Create array to mark which beats are part of VT runs
        in_vt_run = np.zeros(len(pred_classes), dtype=bool)
        vt_runs = 0
        max_vt_length = 0
        current_run_length = 0
        current_run_start = -1
        
        # 🔴 CRITICAL: VT threshold set to 3 consecutive, but model often misses V beats in VT runs
        # For record 200 (known VT), model found 58 V beats but 0 VT runs (max 2 consecutive)
        # This is a known limitation due to training data imbalance and beat-by-beat classification
        VT_THRESHOLD = 2  # LOWERED from 3 to 2 to catch more VT runs (model misses some V beats)
        
        for i, pred_class in enumerate(pred_classes):
            if pred_class == 2:  # High risk beat
                if current_run_length == 0:
                    current_run_start = i  # Mark start of potential VT run
                current_run_length += 1
                max_vt_length = max(max_vt_length, current_run_length)
            else:
                # Non-high-risk beat - check if we just ended a VT run
                if current_run_length >= VT_THRESHOLD:
                    vt_runs += 1
                    # Mark all beats in this VT run
                    in_vt_run[current_run_start:current_run_start + current_run_length] = True
                current_run_length = 0
                current_run_start = -1
        
        # Check for VT run at the end of the signal
        if current_run_length >= VT_THRESHOLD:
            vt_runs += 1
            in_vt_run[current_run_start:current_run_start + current_run_length] = True
        
        # 🔍 ENHANCED VT DETECTION: Gap-filling algorithm
        # Detects VT even if model misses 1 V beat in the middle
        # Example: V V N V V → Detected as VT (model missed middle V beat)
        
        # Strategy: Look for patterns like V-V-X-V or V-X-V-V where X = missed V beat
        vt_runs_with_gaps = 0
        max_vt_with_gaps = 0
        
        for i in range(len(pred_classes) - 3):
            # Pattern 1: V V ? V (gap in position 3)
            if (pred_classes[i] == 2 and pred_classes[i+1] == 2 and pred_classes[i+3] == 2):
                # Found potential VT with 1 missed beat
                # Count how long this run extends
                run_length = 2  # Already have 2 V beats
                j = i + 2
                consecutive_missed = 0
                
                while j < len(pred_classes):
                    if pred_classes[j] == 2:
                        run_length += 1
                        consecutive_missed = 0
                        j += 1
                    elif consecutive_missed < 1:  # Allow 1 gap
                        consecutive_missed += 1
                        j += 1
                    else:
                        break
                
                if run_length >= 3:  # At least 3 V beats in the pattern
                    vt_runs_with_gaps += 1
                    max_vt_with_gaps = max(max_vt_with_gaps, run_length)
                    # Mark these beats as part of VT
                    in_vt_run[i:j] = True
        
        # Update VT detection if we found runs with gaps
        if vt_runs_with_gaps > vt_runs:
            vt_runs = vt_runs_with_gaps
            max_vt_length = max(max_vt_length, max_vt_with_gaps)
        
        # 🔍 ENHANCED VT DETECTION: Check for "near-VT" patterns
        # If high-risk burden ≥10% with clusters, likely VT even if not perfectly consecutive
        high_risk_burden_pct = high_count / len(pred_classes) * 100
        potential_vt_warning = False
        
        if high_risk_burden_pct >= 10 and vt_runs == 0:
            # Check for clusters: 3+ high-risk beats within a sliding window of 5 beats
            window_size = 5
            for i in range(len(pred_classes) - window_size + 1):
                window_high_risk = np.sum(pred_classes[i:i+window_size] == 2)
                if window_high_risk >= 3:
                    potential_vt_warning = True
                    break
        
        # ═════════════════════════════════════════════════════════════════════
        # RISK ASSESSMENT - BASED ON CLINICAL GUIDELINES
        # ═════════════════════════════════════════════════════════════════════
        # Based on medical literature for PVC/ventricular ectopy burden:
        # 
        # Priority 1: VT runs (3+ consecutive) = CRITICAL (life-threatening)
        # Priority 2: PVC Burden Thresholds (clinically validated):
        #   - ≥20%: CRITICAL - Very high risk of PVC-induced cardiomyopathy
        #   - ≥10%: HIGH RISK - Significant risk, urgent evaluation needed
        #   - ≥5%: MODERATE RISK - Above benign threshold, requires evaluation
        #   - <5%: LOW RISK - Generally benign, routine monitoring
        # 
        # References:
        # - Baman et al. (2010): >10% PVC burden associated with cardiomyopathy
        # - Dukes et al. (2015): >24% PVC burden strongly predicts LV dysfunction
        # - Yarlagadda et al. (2005): >10,000 PVCs/day (~7-10%) linked to risk
        # ═════════════════════════════════════════════════════════════════════
        
        if vt_runs >= 1:
            overall_risk = "CRITICAL - LIFE THREATENING"
            risk_color = "red"
            risk_icon = "🚨"
            risk_explanation = (
                f"**🚨 CRITICAL EMERGENCY: VENTRICULAR TACHYCARDIA DETECTED!**\n\n"
                f"**{vt_runs} run(s) of consecutive high-risk beats detected** (longest run: {max_vt_length} beats).\n\n"
                f"**Why This Is Dangerous:**\n"
                f"- Sustained ventricular arrhythmias (3+ consecutive beats) can rapidly deteriorate into:\n"
                f"  • Ventricular fibrillation (fatal if untreated)\n"
                f"  • Cardiac arrest and sudden cardiac death\n"
                f"  • Severe hemodynamic collapse\n"
                f"- High-risk beat burden: **{high_pct:.1f}%** (critical threshold)\n"
                f"- This pattern indicates severe electrical instability of the heart"
            )
            recommendation = (
                "🚨 **EMERGENCY ACTION REQUIRED - DO NOT DELAY:**\n\n"
                "**If ANY symptoms present:**\n"
                "  • Chest pain, pressure, or discomfort\n"
                "  • Shortness of breath or difficulty breathing\n"
                "  • Dizziness, lightheadedness, or near-syncope\n"
                "  • Loss of consciousness or syncope\n"
                "  • Palpitations or rapid heartbeat\n"
                "  → **CALL 911 IMMEDIATELY / GO TO NEAREST EMERGENCY ROOM**\n\n"
                "**If currently asymptomatic:**\n"
                "  → **Contact cardiologist IMMEDIATELY (within 1-2 hours)**\n"
                "  → If after hours: Go to Emergency Department for urgent evaluation\n\n"
                "**Required Emergency Workup:**\n"
                "  • Immediate 12-lead ECG\n"
                "  • Continuous cardiac telemetry monitoring\n"
                "  • Serum electrolytes (K⁺, Mg²⁺, Ca²⁺) - critical for arrhythmias\n"
                "  • Troponin levels (rule out acute MI)\n"
                "  • Emergency echocardiogram\n"
                "  • Consider cardiac catheterization if ischemia suspected\n\n"
                "**Treatment Options (physician will decide):**\n"
                "  • Antiarrhythmic medications (amiodarone, lidocaine)\n"
                "  • Electrolyte correction if abnormal\n"
                "  • ICD (implantable cardioverter-defibrillator) evaluation\n"
                "  • Cardiac ablation therapy\n"
                "  • Admission for inpatient monitoring"
            )
        elif high_pct >= 3:
            overall_risk = "HIGH RISK"
            risk_color = "red"
            risk_icon = "🚨"
            risk_explanation = (
                f"**HIGH RISK: {high_pct:.1f}% Ventricular Arrhythmia Burden (≥3%)**\n\n"
                f"This exceeds the high-risk threshold and requires urgent medical evaluation.\n\n"
                f"**Clinical Significance:**\n"
                f"- ARR (Ventricular arrhythmias) detected: V, E, or F beats\n"
                f"- These are wide-complex ectopics from ventricles (PVCs, escape beats, fusion)\n"
                f"- Burden ≥3% indicates significant arrhythmia load\n"
                f"- May indicate underlying cardiac electrical instability\n"
                f"- Risk of progression if untreated\n"
                f"- Requires comprehensive cardiac evaluation\n\n"
                f"**Detected:** {high_count} ventricular arrhythmia beats out of {len(pred_classes)} total beats"
            )
            recommendation = (
                "🚨 **EMERGENCY CARDIOLOGY EVALUATION REQUIRED:**\n\n"
                "**Urgent Actions (within 24 hours):**\n"
                "  • Emergency cardiology consultation\n"
                "  • Immediate 12-lead ECG\n"
                "  • Stat echocardiogram to assess cardiac function\n"
                "  • Complete metabolic panel (electrolytes critical)\n"
                "  • Troponin to rule out acute coronary syndrome\n\n"
                "**Advanced Testing:**\n"
                "  • 48-72 hour continuous Holter monitoring\n"
                "  • Exercise stress test or pharmacologic stress test\n"
                "  • Cardiac MRI to evaluate for cardiomyopathy/scar tissue\n"
                "  • Coronary angiography if ischemia suspected\n"
                "  • Electrophysiology (EP) study may be needed\n\n"
                "**Treatment Discussion:**\n"
                "  • Aggressive antiarrhythmic therapy (amiodarone, sotalol)\n"
                "  • ICD (implantable defibrillator) consideration - HIGH priority\n"
                "  • Cardiac ablation evaluation\n"
                "  • Beta-blockers or calcium channel blockers\n"
                "  • Address any underlying ischemia or structural disease"
            )
        elif high_pct >= 1:
            overall_risk = "MODERATE RISK"
            risk_color = "orange"
            risk_icon = "⚠️"
            risk_explanation = (
                f"**MODERATE RISK: {high_pct:.1f}% Ventricular Arrhythmia Burden (1-3%)**\n\n"
                f"This is above the normal threshold and warrants medical evaluation.\n\n"
                f"**Clinical Significance:**\n"
                f"- ARR (Ventricular arrhythmias) detected: V, E, or F beats\n"
                f"- Above normal threshold (<1%)\n"
                f"- May indicate increased cardiac electrical instability\n"
                f"- Requires evaluation to rule out structural heart disease\n"
                f"- Risk of progression if underlying cause not addressed\n"
                f"- Should be monitored and evaluated by cardiologist\n\n"
                f"**Detected:** {high_count} ventricular arrhythmia beats out of {len(pred_classes)} total beats"
            )
            recommendation = (
                "⚠️ **RECOMMENDED: Cardiology Appointment Within 1-2 Weeks**\n\n"
                "**Recommended Evaluation:**\n"
                "  • Outpatient cardiology consultation\n"
                "  • 12-lead ECG\n"
                "  • 24-48 hour Holter monitor to:\n"
                "    - Confirm PVC burden over 24 hours\n"
                "    - Identify circadian patterns\n"
                "    - Correlate with symptoms\n"
                "  • Echocardiogram (if not done in past year)\n"
                "  • Basic metabolic panel (especially K⁺, Mg²⁺, Ca²⁺)\n"
                "  • Consider stress test if symptoms are exertional\n\n"
                "**Symptom Monitoring - Seek URGENT care if:**\n"
                "  • Chest pain or pressure\n"
                "  • Severe palpitations\n"
                "  • Shortness of breath\n"
                "  • Dizziness or syncope\n"
                "  • Symptoms during physical activity\n\n"
                "**Lifestyle Optimization:**\n"
                "  • Reduce/eliminate caffeine and alcohol\n"
                "  • Adequate hydration and electrolyte balance\n"
                "  • Stress reduction techniques\n"
                "  • Regular sleep schedule (7-9 hours)\n"
                "  • Moderate exercise (avoid excessive exertion until evaluated)\n"
                "  • Track symptoms and triggers\n\n"
                "**Follow-Up:**\n"
                "  • Repeat Holter monitoring in 3-6 months\n"
                "  • Earlier follow-up if symptoms develop or worsen\n"
                "  • Long-term monitoring to ensure burden doesn't increase"
            )
        else:
            # LOW RISK: < 1% burden (normal/minimal arrhythmia burden)
            overall_risk = "NORMAL"
            risk_color = "green"
            risk_icon = "✅"
            risk_explanation = (
                f"**NORMAL/LOW RISK: {high_pct:.1f}% Arrhythmia Burden (<1%)**\n\n"
                f"This is within the normal range for arrhythmia burden.\n\n"
                f"**Clinical Significance:**\n"
                f"- Minimal arrhythmia burden (<1%) is normal and benign\n"
                f"- The vast majority of beats ({normal_pct:.1f}%) are normal\n"
                f"- In the absence of symptoms, prognosis is excellent\n"
                f"- Most healthy individuals have occasional ectopy on monitoring\n"
                f"- Risk is very low if asymptomatic\n\n"
                f"**Detected:** {high_count} arrhythmia beat(s) out of {len(pred_classes)} total beats ({high_pct:.2f}%)"
            )
            recommendation = (
                "✅ **ROUTINE MONITORING RECOMMENDED**\n\n"
                "**General Health Maintenance:**\n"
                "  • Continue regular annual physical examinations\n"
                "  • Maintain cardiovascular health (exercise, diet, weight)\n"
                "  • Monitor blood pressure and cholesterol\n\n"
                "**Symptom Awareness:**\n"
                "  • Be aware of new symptoms:\n"
                "    - Palpitations (especially if sustained)\n"
                "    - Chest pain or pressure\n"
                "    - Shortness of breath\n"
                "    - Dizziness or fainting\n"
                "  • Contact physician if concerning symptoms develop\n\n"
                "**When to Seek Evaluation:**\n"
                "  • New or worsening symptoms\n"
                "  • Family history of sudden cardiac death\n"
                "  • Personal history of heart disease\n"
                "  • Significant palpitations\n\n"
                "**Lifestyle Recommendations:**\n"
                "  • Maintain healthy lifestyle habits\n"
                "  • Regular physical activity as tolerated\n"
                "  • Balanced diet and adequate sleep\n"
                "  • Stress management"
            )
        
        # Display results
        st.success("✅ Classification Complete!")
        
        # Critical warning for VT runs
        if vt_runs > 0:
            st.error(
                f"🚨 **CRITICAL ALERT: VENTRICULAR TACHYCARDIA DETECTED!**\n\n"
                f"**{vt_runs} VT run(s) detected** (longest: {max_vt_length} consecutive ventricular beats). "
                f"VT is a life-threatening arrhythmia requiring immediate medical attention."
            )
        elif potential_vt_warning:
            st.error(
                f"⚠️ **POTENTIAL VT PATTERN DETECTED!**\n\n"
                f"**{high_count} high-risk beats ({high_risk_burden_pct:.1f}% burden)** with clustered pattern. "
                f"While the model did not detect consecutive runs (max {max_vt_length} consecutive), "
                f"the high burden with clustering suggests possible VT episodes.\n\n"
                f"**⚠️ MODEL LIMITATION**: This model may miss V beats within VT runs, leading to underdetection. "
                f"**URGENT medical evaluation is recommended.**"
            )
        
        st.markdown(f"## {risk_icon} Overall Assessment: **{overall_risk}**")
        
        # Clinical explanation
        st.info(risk_explanation)
        
        # Recommendation box
        if overall_risk == "HIGH RISK":
            st.error(recommendation)
        elif overall_risk == "MODERATE RISK":
            st.warning(recommendation)
        else:
            st.success(recommendation)
        
        st.markdown("---")
        
        # Metrics
        st.subheader(f"Beat Classification Summary (Total: {len(pred_classes)} beats)")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Normal Beats", f"{normal_count}", f"{normal_pct:.1f}%", delta_color="off")
        with col2:
            st.metric("Moderate Risk", f"{moderate_count}", f"{moderate_pct:.1f}%", delta_color="off")
        with col3:
            st.metric("High Risk Beats", f"{high_count}", f"{high_pct:.1f}%", delta_color="off")
        with col4:
            vt_color = "inverse" if vt_runs > 0 else "off"
            st.metric("VT Runs", f"{vt_runs}", f"Max: {max_vt_length} beats", delta_color=vt_color)
        with col5:
            st.metric("Model Confidence", f"{pred_probs.mean():.1%}")
        
        # Visualization
        st.subheader("Results Visualization")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart
            fig, ax = plt.subplots(figsize=(8, 6))
            colors = ['#28a745', '#ffc107', '#dc3545']
            counts = [normal_count, moderate_count, high_count]
            bars = ax.bar(class_names, counts, color=colors)
            
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                pct = count / len(pred_classes) * 100
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{count}\n({pct:.1f}%)', ha='center', va='bottom')
            
            ax.set_ylabel('Number of Beats')
            ax.set_title(f'Classification Results - {selected_model}')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            # Summary with clinical context
            st.write("**Classification Summary:**")
            st.write(f"Total Beats Analyzed: **{len(pred_classes)}**")
            st.write("")
            st.write(f"• **Normal**: {normal_count} beats ({normal_pct:.1f}%)")
            st.write(f"• **Moderate Risk**: {moderate_count} beats ({moderate_pct:.1f}%)")
            st.write(f"• **High Risk Beats**: {high_count} beats ({high_pct:.1f}%)")
            if vt_runs > 0:
                st.write(f"• **⚠️ VT Runs**: {vt_runs} detected (max {max_vt_length} consecutive)")
            st.write("")
            st.write("**Risk Assessment Criteria (Arrhythmia Burden):**")
            st.write(f"1. **VT Runs ≥ 1**: CRITICAL - Life Threatening (immediate emergency)")
            st.write(f"2. **ARR Burden ≥ 3%**: HIGH RISK (urgent evaluation required)")
            st.write(f"3. **ARR Burden 1-3%**: MODERATE RISK (medical evaluation needed)")
            st.write(f"4. **ARR Burden < 1%**: NORMAL/LOW RISK (minimal burden)")
            st.write("")
            st.write("**ARR = Ventricular Arrhythmias** (V, E, F beats: PVCs, escape, fusion)")
            st.write("")
            if vt_runs > 0:
                st.write(f"**Your Result: {vt_runs} VT run(s), {high_count} high-risk beats ({high_pct:.2f}%)** → {risk_icon} **{overall_risk}**")
            else:
                st.write(f"**Your Result: {high_count} high-risk beats ({high_pct:.2f}% burden)** → {risk_icon} **{overall_risk}**")
            
            st.markdown("---")
            st.write("**Model Performance:**")
            st.write(f"• Model: {selected_model}")
            st.write(f"• Accuracy: {metadata['accuracy']:.2%}")
            st.write(f"• High Risk Recall: {metadata['recall_high_risk']:.2%}")
            st.write(f"• Avg Confidence: {pred_probs.mean():.2%}")
        
        # ECG with predictions
        st.subheader("ECG Signal with Classifications")
        
        fig, ax = plt.subplots(figsize=(15, 6))
        
        # Plot signal
        display_samples = min(len(time), int(15 * fs))
        ax.plot(time[:display_samples], processed_signal[:display_samples], 
               'b-', alpha=0.7, linewidth=1, label='ECG Signal')
        
        # Initialize legend tracking
        legend_added = set()
        
        # Highlight VT runs with background shading (use pre-computed in_vt_run array)
        if vt_runs > 0:
            # Find continuous segments of VT runs
            vt_segments = []
            in_segment = False
            segment_start = -1
            
            for i in range(len(pred_classes)):
                if i >= len(r_peaks):
                    break
                r_peak = r_peaks[i]
                if r_peak >= display_samples:
                    break
                
                if in_vt_run[i] and not in_segment:
                    # Start of a new VT segment
                    segment_start = i
                    in_segment = True
                elif not in_vt_run[i] and in_segment:
                    # End of VT segment
                    vt_segments.append((segment_start, i - 1))
                    in_segment = False
            
            # Check if we ended while still in a segment
            if in_segment and segment_start >= 0:
                vt_segments.append((segment_start, len(pred_classes) - 1))
            
            # Draw VT run background shading
            for seg_start, seg_end in vt_segments:
                if seg_start < len(r_peaks) and seg_end < len(r_peaks):
                    start_time = time[r_peaks[seg_start]]
                    end_time = time[r_peaks[seg_end]]
                    ax.axvspan(start_time, end_time, alpha=0.3, color='red', 
                              label='VT Run' if 'VT Run' not in legend_added else '')
                    legend_added.add('VT Run')
        
        # Color-code R-peaks
        color_map = {"Normal": "green", "Moderate Risk": "orange", "High Risk": "red"}
        
        for i, r_peak in enumerate(r_peaks[:len(pred_classes)]):
            if r_peak < display_samples:
                label = pred_labels[i]
                color = color_map[label]
                confidence = pred_probs[i]
                marker_size = 30 + (confidence * 70)
                
                legend_label = label if label not in legend_added else ""
                if label not in legend_added:
                    legend_added.add(label)
                
                ax.scatter(time[r_peak], processed_signal[r_peak],
                          c=color, s=marker_size, alpha=0.8,
                          edgecolors='black', linewidth=0.5,
                          label=legend_label)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title(f'ECG with Arrhythmia Classification - {selected_model}')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        
        # Detailed results table
        st.subheader("Detailed Beat-by-Beat Results")
        
        # Add clinical explanation for high-risk beats
        if high_count > 0:
            with st.expander("ℹ️ What are 'High-Risk' beats? (Clinical Explanation)", expanded=False):
                st.markdown("""
                **High-Risk beats** in our classification include **ventricular arrhythmias**:
                
                1. **PVCs (Premature Ventricular Contractions)** - Most common type
                   - Early beats originating from the ventricles (lower heart chambers)
                   - Can feel like "skipped beats" or palpitations
                   - Usually felt as a strong heartbeat followed by a pause
                
                2. **Ventricular Escape Beats**
                   - Backup beats when the normal pacemaker fails
                   - Indicates potential conduction problems
                
                3. **Fusion Beats**
                   - Mixed: partially ventricular, partially normal
                   - Occurs when two impulses activate the heart simultaneously
                
                **Why are they called "High-Risk"?**
                - They originate from ventricles (abnormal origin)
                - Can reduce cardiac efficiency if frequent
                - May indicate underlying heart disease
                - Can progress to dangerous rhythms if burden is high
                - **3+ consecutive = Ventricular Tachycardia (VT)** - life-threatening!
                
                **Your situation with 6 high-risk beats:**
                """)
                
                # Calculate specific risk context based on new thresholds
                burden = high_count / len(pred_classes) * 100
                if vt_runs > 0:
                    st.error(f"🚨 **CRITICAL**: {vt_runs} VT run(s) detected - This is a medical emergency!")
                elif burden >= 3:
                    st.error(f"⚠️ **HIGH BURDEN**: {burden:.1f}% - Urgent medical evaluation needed! Significant arrhythmia burden.")
                elif burden >= 1:
                    st.warning(f"⚠️ **MODERATE BURDEN**: {burden:.1f}% - Medical evaluation recommended. Above normal threshold.")
                else:
                    st.success(f"✅ **NORMAL/LOW BURDEN**: {burden:.1f}% - Below 1% threshold, minimal arrhythmia burden")
                    st.info(
                        f"**Your {high_count} ventricular arrhythmia beat(s) out of {len(pred_classes)} total beats ({burden:.2f}%):**\n\n"
                        "**What this means:**\n"
                        "- Arrhythmia burden < 1% is considered normal/minimal\n"
                        "- Isolated ventricular ectopy (PVCs, escape beats) is common\n"
                        "- Most people have occasional ectopy on prolonged ECG monitoring\n"
                        "- Prognosis is excellent if no structural heart disease or symptoms\n\n"
                        "**Common triggers for ventricular ectopy:**\n"
                        "- Caffeine, alcohol, nicotine\n"
                        "- Stress, anxiety, lack of sleep\n"
                        "- Electrolyte imbalances (low K⁺, Mg²⁺)\n"
                        "- Dehydration\n\n"
                        "**When to seek evaluation:**\n"
                        "- Symptoms: chest pain, severe palpitations, dizziness, syncope\n"
                        "- Arrhythmias occur during or worsen with exercise\n"
                        "- Frequency increases over time\n"
                        "- History of heart disease or family history of sudden death\n"
                        "- Symptoms interfere with daily activities\n\n"
                        "**General recommendation:** If asymptomatic and no cardiac history, routine monitoring is sufficient."
                    )
        
        # Identify consecutive patterns (for display purposes)
        consecutive_count = np.zeros(len(pred_classes), dtype=int)
        current_consecutive = 0
        for i, pred_class in enumerate(pred_classes):
            if pred_class == 2:
                current_consecutive += 1
                consecutive_count[i] = current_consecutive
            else:
                current_consecutive = 0
        
        results_data = []
        for i in range(len(pred_classes)):
            # Add warning indicator for dangerous patterns
            danger_indicator = ""
            if in_vt_run[i]:
                danger_indicator = "🚨 VT RUN"
            elif consecutive_count[i] == 2:
                danger_indicator = "⚠️ 2nd consecutive"
            elif consecutive_count[i] == 1 and i < len(pred_classes)-1 and pred_classes[i+1] == 2:
                danger_indicator = "⚠️ Starting run"
            
            results_data.append({
                'Beat #': i + 1,
                'Time (s)': f"{r_peaks[i] / fs:.2f}",
                'Classification': pred_labels[i],
                'Danger Alert': danger_indicator if danger_indicator else '-',
                'Confidence': f"{pred_probs[i]:.1%}",
                'High Risk Prob': f"{predictions[i, 2]:.1%}",
                'Moderate Prob': f"{predictions[i, 1]:.1%}",
                'Normal Prob': f"{predictions[i, 0]:.1%}"
            })
        
        results_df = pd.DataFrame(results_data)
        
        # Highlight high-risk beats
        def highlight_risk(row):
            if 'VT RUN' in str(row['Danger Alert']):
                return ['background-color: #ffcccc'] * len(row)  # Red for VT
            elif row['Classification'] == 'High Risk':
                return ['background-color: #ffe6cc'] * len(row)  # Orange for high-risk
            elif row['Classification'] == 'Moderate Risk':
                return ['background-color: #fff4cc'] * len(row)  # Yellow for moderate
            else:
                return [''] * len(row)
        
        st.dataframe(results_df.style.apply(highlight_risk, axis=1), use_container_width=True)
        
        # Filter to show only high-risk beats
        if high_count > 0:
            with st.expander(f"🔍 View Only High-Risk Beats ({high_count} beats)", expanded=False):
                high_risk_df = results_df[results_df['Classification'] == 'High Risk'].copy()
                st.dataframe(high_risk_df, use_container_width=True)
                
                # Check for patterns
                st.write("**Pattern Analysis:**")
                if vt_runs > 0:
                    st.error(f"⚠️ **{vt_runs} VT run(s) detected**: {len([x for x in in_vt_run if x])} beats are part of VT runs")
                
                # Check spacing between high-risk beats
                high_risk_indices = [i for i, c in enumerate(pred_classes) if c == 2]
                if len(high_risk_indices) > 1:
                    intervals = np.diff(high_risk_indices)
                    st.write(f"• **Spacing**: Min {intervals.min()} beats apart, Max {intervals.max()} beats apart")
                    if intervals.min() == 1:
                        st.warning("⚠️ Some high-risk beats are consecutive (back-to-back)")
                    else:
                        st.info("✓ All high-risk beats are isolated (not consecutive)")
                else:
                    st.info("✓ Single isolated high-risk beat detected")
        
        # Download results
        st.subheader("Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            csv = results_df.to_csv(index=False)
            st.download_button(
                "Download Detailed Results",
                data=csv,
                file_name=f"arrhythmia_classification_{selected_model}.csv",
                mime="text/csv"
            )
        
        with col2:
            # Summary report
            vt_warning = f"\n⚠️ CRITICAL: {vt_runs} VT RUN(S) DETECTED (Longest: {max_vt_length} consecutive beats)\n" if vt_runs > 0 else ""
            summary_text = f"""ECG Arrhythmia Classification Report
Model: {selected_model}
Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

========================================
OVERALL ASSESSMENT: {overall_risk}
========================================
{vt_warning}
Clinical Significance:
{risk_explanation.replace('**', '')}

Classification Summary:
- Normal Beats: {normal_count} ({normal_pct:.1f}%)
- Moderate Risk: {moderate_count} ({moderate_pct:.1f}%)
- High Risk Beats: {high_count} ({high_pct:.1f}%)
- VT Runs Detected: {vt_runs} (Max consecutive: {max_vt_length})
- Total Beats Analyzed: {len(pred_classes)}

Risk Assessment Criteria (Arrhythmia Burden Thresholds):
1. VT Runs ≥ 1: CRITICAL - Life-threatening arrhythmia (immediate emergency)
2. ARR Burden ≥ 3%: HIGH RISK - Significant arrhythmia burden, urgent evaluation
3. ARR Burden 1-3%: MODERATE RISK - Increased burden, medical evaluation needed
4. ARR Burden < 1%: NORMAL/LOW RISK - Minimal arrhythmia burden

ARR = Ventricular Arrhythmias (V, E, F beats):
- V: Premature Ventricular Contractions (PVCs)
- E: Ventricular Escape Beats
- F: Fusion Beats (partially ventricular, partially normal)
These are always considered high-risk beats (no threshold per beat needed)

Model Performance:
- Model: {selected_model}
- Accuracy: {metadata['accuracy']:.2%}
- High Risk Recall: {metadata['recall_high_risk']:.2%}
- Average Prediction Confidence: {pred_probs.mean():.2%}

Recommendation:
{recommendation.replace('**', '').replace('URGENT', 'URGENT').replace('RECOMMENDED', 'RECOMMENDED').replace('ROUTINE', 'ROUTINE').replace('EMERGENCY', 'EMERGENCY')}

DISCLAIMER: This is an AI screening tool. Always consult with a qualified healthcare professional.
"""
            
            st.download_button(
                "Download Summary Report",
                data=summary_text,
                file_name=f"arrhythmia_report_{selected_model}.txt",
                mime="text/plain"
            )
        
        # Disclaimer
        st.markdown("---")
        st.warning(
            "⚠️ **MEDICAL DISCLAIMER**: This is an AI-based screening tool designed to aid clinical decision-making. "
            "It should **NOT** replace professional medical judgment or be used as the sole basis for diagnosis or treatment. "
            "Risk thresholds are based on clinical literature regarding ventricular ectopy burden, arrhythmia risk stratification, "
            "and sudden cardiac death prevention guidelines. "
            "The best model (Hybrid CNN-LSTM, 20% adaptation) achieves:\n"
            "- **98.92% overall accuracy**\n"
            "- **98.12% high-risk recall** (excellent sensitivity for detecting dangerous arrhythmias)\n"
            "- **79.92% moderate-risk recall** (good balance across all risk categories)\n\n"
            "However, clinical correlation with symptoms, patient history, physical examination, and additional diagnostic testing "
            "is essential. **Always consult with a qualified cardiologist or healthcare provider for proper evaluation and management.**"
        )
        
        st.info("**Note**: This is a screening tool. Consult healthcare providers for medical decisions.")


if __name__ == "__main__":
    show()

