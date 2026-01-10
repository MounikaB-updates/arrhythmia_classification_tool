# 🚀 Quick Deployment Guide

## **Option 1: Docker (Recommended - Works Everywhere!)**

### Prerequisites
- Install Docker Desktop: https://www.docker.com/products/docker-desktop

### Deploy in 2 Commands
```bash
cd /Users/monicabolla/projects/ecg-analysis/arrhythmia_classification

# Build and run
docker-compose up --build
```

**That's it!** Open: http://localhost:8501

---

## **Option 2: Render.com (Free Cloud Hosting)**

### Steps:
1. Go to: https://render.com/
2. Sign up with GitHub
3. Click **"New +"** → **"Web Service"**
4. Connect your repository: `Mounika-Bolla/arrhythmia_classification`
5. Settings:
   - **Name**: `arrhythmia-classification`
   - **Environment**: `Docker`
   - **Plan**: `Free`
6. Click **"Create Web Service"**

**Done!** Your app will be live in 5 minutes at: `https://arrhythmia-classification.onrender.com`

---

## **Option 3: Railway.app (Easiest!)**

### Steps:
1. Go to: https://railway.app/
2. Click **"Start a New Project"**
3. Select **"Deploy from GitHub repo"**
4. Choose: `Mounika-Bolla/arrhythmia_classification`
5. Railway auto-detects Dockerfile and deploys!

**Done!** Get your URL from the Railway dashboard.

---

## **Option 4: Fly.io (Fast & Free)**

### Install Fly CLI:
```bash
# macOS
brew install flyctl

# Or use curl
curl -L https://fly.io/install.sh | sh
```

### Deploy:
```bash
cd /Users/monicabolla/projects/ecg-analysis/arrhythmia_classification

# Login
flyctl auth login

# Launch (follow prompts)
flyctl launch

# Deploy
flyctl deploy
```

**Done!** Your app is live globally!

---

## **Option 5: Local (No Docker)**

```bash
cd /Users/monicabolla/projects/ecg-analysis/arrhythmia_classification

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run
streamlit run app.py
```

Open: http://localhost:8501

---

## **Comparison**

| Platform | Speed | Cost | Ease | Best For |
|----------|-------|------|------|----------|
| **Docker (Local)** | ⚡ Instant | Free | ⭐⭐⭐ | Development |
| **Render.com** | 🐢 5 min | Free | ⭐⭐⭐⭐⭐ | Production |
| **Railway.app** | ⚡ 3 min | Free | ⭐⭐⭐⭐⭐ | Quick demo |
| **Fly.io** | ⚡ 2 min | Free | ⭐⭐⭐⭐ | Global access |
| **Local** | ⚡ Instant | Free | ⭐⭐⭐ | Testing |

---

## **Recommended: Railway.app**

**Why?**
- ✅ Auto-detects Dockerfile
- ✅ No configuration needed
- ✅ Free tier (500 hours/month)
- ✅ Automatic HTTPS
- ✅ GitHub auto-deploy on push

**Just connect your GitHub and click deploy!** 🚀

