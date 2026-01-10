# 🚀 ECG Analysis App - Deployment Guide

## Prerequisites

- GitHub account
- Your project pushed to GitHub
- Models in `output_adaption/models_adaptation/` folder

---

## ⭐ Option 1: Streamlit Cloud (FASTEST - 5 minutes)

### Step 1: Prepare Your Repository

1. **Create `requirements.txt`**:

```bash
cd /Users/monicabolla/projects/ecg-analysis/arrhythmia_classification
cat > requirements.txt << EOF
streamlit==1.31.0
numpy==1.24.3
pandas==2.0.3
matplotlib==3.7.2
scipy==1.11.2
tensorflow==2.15.0
wfdb==4.1.0
scikit-learn==1.3.0
seaborn==0.12.2
EOF
```

2. **Create `.streamlit/config.toml`** (for better UI):

```bash
mkdir -p .streamlit
cat > .streamlit/config.toml << EOF
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
maxUploadSize = 50
enableXsrfProtection = true
enableCORS = false

[browser]
gatherUsageStats = false
EOF
```

3. **Update `app.py` for deployment**:

Make sure your `app.py` has the correct paths:

```python
# In app.py, ensure models are loaded correctly
# Use relative paths, not absolute
model_path = "output_adaption/models_adaptation/exp6_20pct/Hybrid_CNN_LSTM_best.keras"
```

4. **Commit and push to GitHub**:

```bash
git add .
git commit -m "Prepare for deployment"
git push origin main
```

### Step 2: Deploy to Streamlit Cloud

1. Go to https://share.streamlit.io/
2. Click **"New app"**
3. Connect your GitHub account
4. Select:
   - **Repository**: `monicabolla/ecg-analysis` (or your repo name)
   - **Branch**: `main`
   - **Main file**: `arrhythmia_classification/app.py`
5. Click **"Deploy"**

🎉 **Done!** Your app will be live at `https://your-app-name.streamlit.app`

### Step 3: Configure Secrets (if needed)

If you have API keys or secrets:

1. In Streamlit Cloud dashboard → Your app → Settings → Secrets
2. Add secrets in TOML format:
```toml
[secrets]
api_key = "your_key_here"
```

---

## 🐳 Option 2: Docker + Any Cloud (RECOMMENDED for Production)

### Step 1: Create Dockerfile

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Run app
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Step 2: Create `.dockerignore`

```
# .dockerignore
__pycache__
*.pyc
*.pyo
*.pyd
.Python
venv/
.env
.git
.gitignore
*.md
notebooks/
data/mitbih/*
!data/mitbih/200.*
*.ipynb
.DS_Store
```

### Step 3: Build and Test Locally

```bash
# Build
docker build -t ecg-analysis-app .

# Test locally
docker run -p 8501:8501 ecg-analysis-app

# Open browser to http://localhost:8501
```

### Step 4: Deploy to Cloud

#### **Option A: Google Cloud Run** (Auto-scaling, Pay-per-use)

```bash
# Install Google Cloud SDK
# https://cloud.google.com/sdk/docs/install

# Login
gcloud auth login

# Set project
gcloud config set project YOUR_PROJECT_ID

# Build and push to Google Container Registry
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/ecg-analysis

# Deploy to Cloud Run
gcloud run deploy ecg-analysis \
  --image gcr.io/YOUR_PROJECT_ID/ecg-analysis \
  --platform managed \
  --region us-central1 \
  --memory 2Gi \
  --cpu 2 \
  --allow-unauthenticated
```

**Cost**: ~$0.10-$1/day (pay only when used)

#### **Option B: AWS EC2** (Fixed server)

```bash
# 1. Launch EC2 instance (t3.medium recommended)
# 2. Connect via SSH
ssh -i your-key.pem ubuntu@your-ec2-ip

# 3. Install Docker
sudo apt update
sudo apt install -y docker.io
sudo systemctl start docker
sudo usermod -aG docker ubuntu

# 4. Upload your code
scp -i your-key.pem -r /path/to/ecg-analysis ubuntu@your-ec2-ip:~/

# 5. Build and run
cd ecg-analysis/arrhythmia_classification
docker build -t ecg-app .
docker run -d -p 80:8501 --restart always ecg-app
```

**Cost**: ~$30-$50/month (t3.medium)

#### **Option C: Heroku** (Easiest Docker deployment)

```bash
# Install Heroku CLI
# https://devcenter.heroku.com/articles/heroku-cli

# Login
heroku login

# Create app
heroku create ecg-analysis-app

# Create heroku.yml
cat > heroku.yml << EOF
build:
  docker:
    web: Dockerfile
run:
  web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
EOF

# Deploy
git add .
git commit -m "Add Heroku config"
git push heroku main
```

**Cost**: $7-$25/month

---

## 🏥 Option 3: Medical Compliance (HIPAA)

If handling **real patient data**, you need HIPAA compliance:

### **Compliant Cloud Providers:**

#### **1. AWS (with HIPAA BAA)**
- Use AWS HealthLake or HIPAA-eligible services
- **Steps**:
  1. Sign AWS Business Associate Agreement (BAA)
  2. Use VPC with private subnets
  3. Enable encryption (at rest and in transit)
  4. Enable CloudTrail for audit logs
  5. Use AWS Certificate Manager for SSL

**Cost**: $100-$500/month (includes compliance overhead)

#### **2. Google Cloud Healthcare API**
- HIPAA compliant by default
- **Steps**:
  1. Enable Healthcare API
  2. Use Cloud Run with VPC connector
  3. Enable audit logs
  4. Use Cloud KMS for encryption

**Cost**: $80-$400/month

#### **3. Azure Health Data Services**
- HIPAA compliant
- Integrated with Azure Active Directory

**Cost**: $100-$500/month

### **Additional HIPAA Requirements:**

```python
# Add to your app.py for HIPAA compliance

import streamlit as st
import logging

# 1. Audit logging
logging.basicConfig(
    filename='audit.log',
    level=logging.INFO,
    format='%(asctime)s - %(user)s - %(action)s'
)

# 2. Session timeout (15 minutes)
st.session_state.setdefault('last_activity', time.time())
if time.time() - st.session_state.last_activity > 900:  # 15 min
    st.session_state.clear()
    st.error("Session expired. Please reload.")
    st.stop()

# 3. No data persistence
# Don't save uploaded ECG files to disk
# Process in memory only

# 4. Disclaimer
st.warning("""
⚠️ HIPAA COMPLIANCE NOTICE:
- This system does not store patient data
- All processing is done in memory
- Session expires after 15 minutes of inactivity
- Do not include patient identifying information
""")
```

---

## 🔒 Security Best Practices

### **1. Add Authentication** (for production)

Using `streamlit-authenticator`:

```python
# pip install streamlit-authenticator
import streamlit_authenticator as stauth

# In app.py
names = ['Doctor Smith', 'Nurse Jones']
usernames = ['dsmith', 'njones']
passwords = ['password123', 'password456']  # Use hashed passwords in production

hashed_passwords = stauth.Hasher(passwords).generate()

authenticator = stauth.Authenticate(
    names, usernames, hashed_passwords,
    'ecg_app', 'secret_key', cookie_expiry_days=1
)

name, authentication_status, username = authenticator.login('Login', 'main')

if authentication_status:
    st.write(f'Welcome *{name}*')
    # Your app code here
elif authentication_status == False:
    st.error('Username/password is incorrect')
elif authentication_status == None:
    st.warning('Please enter your username and password')
```

### **2. Add SSL/HTTPS**

For EC2/custom server:

```bash
# Install Certbot
sudo apt install certbot python3-certbot-nginx

# Get SSL certificate
sudo certbot --nginx -d your-domain.com

# Auto-renewal
sudo certbot renew --dry-run
```

### **3. Rate Limiting**

```python
# In app.py
from functools import lru_cache
import time

@st.cache_data(ttl=60)
def rate_limit(user_ip):
    # Allow max 10 classifications per minute
    pass
```

---

## 📊 Monitoring & Maintenance

### **1. Add Error Tracking (Sentry)**

```bash
pip install sentry-sdk
```

```python
# In app.py
import sentry_sdk
sentry_sdk.init(
    dsn="your-sentry-dsn",
    traces_sample_rate=1.0
)
```

### **2. Performance Monitoring**

```python
# Add to app.py
import time

def log_performance(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        duration = time.time() - start
        logging.info(f"{func.__name__} took {duration:.2f}s")
        return result
    return wrapper
```

### **3. Health Check Endpoint**

```python
# Create health.py
def health_check():
    return {
        "status": "healthy",
        "models_loaded": check_models(),
        "version": "1.0.0"
    }
```

---

## 📱 Mobile-Friendly Deployment

Add to `.streamlit/config.toml`:

```toml
[server]
enableWebsocketCompression = true

[runner]
fastReruns = true
```

Add responsive CSS:

```python
# In app.py
st.markdown("""
<style>
@media (max-width: 768px) {
    .main > div {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)
```

---

## 🎯 Recommended Deployment Path

### **For Demo/Testing:**
1. ✅ **Streamlit Cloud** (free, 5 minutes)
   - Perfect for showing to professors, colleagues
   - No credit card needed

### **For Production (Non-Medical):**
2. ✅ **Google Cloud Run** (auto-scaling, pay-per-use)
   - Handles variable traffic
   - Only pay when used
   - Easy to set up

### **For Medical/HIPAA:**
3. ✅ **AWS with HIPAA BAA** (compliant, scalable)
   - Sign Business Associate Agreement
   - Use HIPAA-eligible services
   - Full audit trail

---

## 🚀 Quick Start Commands

### **For Streamlit Cloud:**
```bash
# Create requirements.txt
echo "streamlit
numpy
pandas
matplotlib
scipy
tensorflow
wfdb
scikit-learn
seaborn" > requirements.txt

# Commit and push
git add .
git commit -m "Deploy to Streamlit Cloud"
git push

# Deploy at https://share.streamlit.io
```

### **For Docker (local test):**
```bash
# Build
docker build -t ecg-app .

# Run
docker run -p 8501:8501 ecg-app

# Open http://localhost:8501
```

---

## 📞 Support & Resources

- **Streamlit Docs**: https://docs.streamlit.io
- **Deployment Tutorials**: https://docs.streamlit.io/streamlit-community-cloud
- **Docker Docs**: https://docs.docker.com
- **HIPAA Compliance**: https://www.hhs.gov/hipaa

---

## ⚠️ Important Notes

1. **Model Size**: Your models are ~20MB total - should work on all platforms
2. **Memory**: Streamlit Cloud free tier (1GB) should be sufficient for your app
3. **Processing Time**: Classification is fast (<5s for 1000 beats)
4. **Patient Data**: If using real patient data, MUST use HIPAA-compliant deployment

---

**Need help?** Let me know which deployment option you want to pursue!

