#!/bin/bash

# ECG Analysis App - Quick Deployment Script

echo "🚀 ECG Analysis App - Deployment Helper"
echo "========================================"
echo ""

# Check if running from correct directory
if [ ! -f "app.py" ]; then
    echo "❌ Error: Please run this script from the arrhythmia_classification directory"
    exit 1
fi

echo "Select deployment option:"
echo "1) Test locally (Docker)"
echo "2) Deploy to Google Cloud Run"
echo "3) Deploy to Heroku"
echo "4) Setup for Streamlit Cloud (manual)"
echo ""
read -p "Enter choice [1-4]: " choice

case $choice in
    1)
        echo ""
        echo "📦 Building Docker image..."
        docker build -t ecg-analysis-app .
        
        if [ $? -eq 0 ]; then
            echo "✅ Build successful!"
            echo ""
            echo "🚀 Starting app on http://localhost:8501"
            echo "   Press Ctrl+C to stop"
            echo ""
            docker run -p 8501:8501 ecg-analysis-app
        else
            echo "❌ Build failed. Please check errors above."
            exit 1
        fi
        ;;
        
    2)
        echo ""
        echo "☁️  Deploying to Google Cloud Run..."
        
        # Check if gcloud is installed
        if ! command -v gcloud &> /dev/null; then
            echo "❌ Google Cloud SDK not found. Please install:"
            echo "   https://cloud.google.com/sdk/docs/install"
            exit 1
        fi
        
        read -p "Enter your Google Cloud Project ID: " project_id
        
        if [ -z "$project_id" ]; then
            echo "❌ Project ID cannot be empty"
            exit 1
        fi
        
        echo "Setting project..."
        gcloud config set project $project_id
        
        echo "Building container..."
        gcloud builds submit --tag gcr.io/$project_id/ecg-analysis
        
        echo "Deploying to Cloud Run..."
        gcloud run deploy ecg-analysis \
            --image gcr.io/$project_id/ecg-analysis \
            --platform managed \
            --region us-central1 \
            --memory 2Gi \
            --cpu 2 \
            --allow-unauthenticated
        
        echo "✅ Deployment complete!"
        ;;
        
    3)
        echo ""
        echo "🟣 Deploying to Heroku..."
        
        # Check if heroku CLI is installed
        if ! command -v heroku &> /dev/null; then
            echo "❌ Heroku CLI not found. Please install:"
            echo "   https://devcenter.heroku.com/articles/heroku-cli"
            exit 1
        fi
        
        read -p "Enter app name (or press Enter for auto-generated): " app_name
        
        if [ -z "$app_name" ]; then
            heroku create
        else
            heroku create $app_name
        fi
        
        # Create heroku.yml if it doesn't exist
        if [ ! -f "heroku.yml" ]; then
            cat > heroku.yml << EOF
build:
  docker:
    web: Dockerfile
run:
  web: streamlit run app.py --server.port=\$PORT --server.address=0.0.0.0
EOF
            echo "✅ Created heroku.yml"
        fi
        
        heroku stack:set container
        
        git add .
        git commit -m "Deploy to Heroku" || echo "No changes to commit"
        git push heroku main || git push heroku master
        
        heroku open
        
        echo "✅ Deployment complete!"
        ;;
        
    4)
        echo ""
        echo "☁️  Streamlit Cloud Setup Instructions:"
        echo ""
        echo "1. Commit and push your code to GitHub:"
        echo "   git add ."
        echo "   git commit -m 'Prepare for deployment'"
        echo "   git push origin main"
        echo ""
        echo "2. Go to https://share.streamlit.io"
        echo "3. Click 'New app'"
        echo "4. Connect your GitHub repository"
        echo "5. Set Main file path: arrhythmia_classification/app.py"
        echo "6. Click 'Deploy'"
        echo ""
        echo "✅ Your app will be live in ~2 minutes!"
        ;;
        
    *)
        echo "❌ Invalid choice"
        exit 1
        ;;
esac

