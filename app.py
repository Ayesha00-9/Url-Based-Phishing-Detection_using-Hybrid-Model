import os
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import torch
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.cluster import KMeans
import whois as whois_lib
import dns.resolver
import psycopg2
import ssl
import socket
from urllib.parse import urlparse
from datetime import datetime
import warnings
from dotenv import load_dotenv
from scripts.autoencoder import Autoencoder
from scripts.gan import Generator
from scripts.safe_browsing import check_url_google_safe_browsing
from feature_extraction import extract_features
from scripts.bert_phishing import predict_phishing

# Load environment variables
load_dotenv()

# Suppress sklearn version warnings
warnings.filterwarnings("ignore", category=UserWarning)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "fallback_secret_key_123!")

# Database Configuration
def get_db_connection():
    try:
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=os.getenv("DB_PORT", "5432"),
            dbname=os.getenv("DB_NAME", "phishing"),
            user=os.getenv("DB_USER", "ayesha"),
            password=os.getenv("DB_PASSWORD", "ayesha")
        )
        return conn
    except Exception as e:
        app.logger.error(f"Database connection failed: {e}")
        return None

def init_db():
    admin_conn = None
    user_conn = None
    try:
        # Connect as admin to create user and database
        admin_conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=os.getenv("DB_PORT", "5432"),
            dbname="postgres",
            user=os.getenv("DB_ADMIN_USER", "postgres"),
            password=os.getenv("DB_ADMIN_PASSWORD", "your_postgres_password")
        )
        admin_conn.autocommit = True  # Needed for database/user creation
        admin_cursor = admin_conn.cursor()
        
        # Create database if not exists
        admin_cursor.execute(f"""
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = %s) THEN
                    PERFORM createdb(%s);
                END IF;
            END $$;
        """, (os.getenv("DB_NAME", "phishing"), os.getenv("DB_NAME", "phishing")))
        
        # Create user if not exists and grant privileges
        admin_cursor.execute("""
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = %s) THEN
                    EXECUTE format('CREATE ROLE %%I WITH LOGIN PASSWORD %%L', %s, %s);
                END IF;
            END $$;
        """, (os.getenv("DB_USER", "ayesha"), os.getenv("DB_USER", "ayesha"), os.getenv("DB_PASSWORD", "ayesha")))
        
        admin_cursor.execute(f"""
            GRANT ALL PRIVILEGES ON DATABASE {os.getenv("DB_NAME", "phishing")} TO {os.getenv("DB_USER", "ayesha")};
            ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON TABLES TO {os.getenv("DB_USER", "ayesha")};
        """)
        
        admin_conn.commit()
        admin_cursor.close()

        # Connect as user to create tables
        user_conn = get_db_connection()
        if user_conn:
            with user_conn.cursor() as cursor:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        name VARCHAR(100) NOT NULL,
                        email VARCHAR(100) UNIQUE NOT NULL,
                        password VARCHAR(255) NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                user_conn.commit()
            app.logger.info("Database initialized successfully")
    except Exception as e:
        app.logger.error(f"Error initializing database: {e}")
        if admin_conn:
            admin_conn.rollback()
        if user_conn:
            user_conn.rollback()
    finally:
        if admin_conn:
            admin_conn.close()
        if user_conn:
            user_conn.close()

# Initialize database on startup
with app.app_context():
    init_db()

# Load ML Models
def load_models():
    models = {}
    try:
        models['isolation_forest'] = joblib.load("models/isolation_forest.pkl")
        models['one_class_svm'] = joblib.load("models/one_class_svm.pkl")
        models['k_means'] = joblib.load("models/k_means.pkl")

        input_dim = 100
        autoencoder = Autoencoder(input_dim=input_dim)
        autoencoder.load_state_dict(torch.load("models/autoencoder.pth"))
        autoencoder.eval()
        models['autoencoder'] = autoencoder

        gan = Generator(input_dim=100)
        gan.load_state_dict(torch.load("models/gan.pth"))
        gan.eval()
        models['gan'] = gan

        app.logger.info("Models loaded successfully")
        return models
    except Exception as e:
        app.logger.error(f"Error loading models: {e}")
        return None

models = load_models()

# Helper Functions
def is_valid_domain(url):
    """Validate URL format and domain"""
    try:
        if not url or ' ' in url:
            return False
            
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
            
        parsed = urlparse(url)
        domain = parsed.netloc.split(':')[0]
        
        if not domain or domain.lower() in ['phishing', 'legitimate', 'localhost', '127.0.0.1']:
            return False
            
        if '.' not in domain:
            return False
            
        if app.debug and domain.endswith('.test'):
            return True
            
        socket.gethostbyname(domain)
        return True
    except Exception:
        return False

def get_ssl_info(url):
    """Get SSL certificate information with proper error handling"""
    if not is_valid_domain(url):
        return False, -1, 'Invalid domain'
    
    try:
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
            
        hostname = urlparse(url).netloc.split(':')[0]
        
        context = ssl.create_default_context()
        context.timeout = 3
        
        with socket.create_connection((hostname, 443), timeout=3) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                expiry = datetime.strptime(cert['notAfter'], '%b %d %H:%M:%S %Y %Z')
                days_left = (expiry - datetime.utcnow()).days
                issuer = dict(x[0] for x in cert['issuer'])
                return True, days_left, issuer.get('organizationName', 'Unknown')
    except Exception as e:
        app.logger.warning(f"SSL Error for {url}: {str(e)}")
        return False, -1, str(e)

def get_final_result(predictions):
    """Determine final classification based on model votes"""
    if not predictions:
        return "Unknown"
        
    phishing_votes = sum(1 for result in predictions.values() if result == "Phishing")
    legitimate_votes = sum(1 for result in predictions.values() if result == "Legitimate")
    return "Phishing" if phishing_votes > legitimate_votes else "Legitimate"

# Flask Routes
@app.before_request
def require_login():
    """Ensure user is logged in for protected routes"""
    allowed_routes = ['login', 'register', 'static']
    if request.endpoint not in allowed_routes and 'user_id' not in session:
        return redirect(url_for('login'))

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/index')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', user_name=session.get('user_name'))

@app.route("/check_url", methods=["POST"])
def check_url():
    if 'user_id' not in session:
        return redirect(url_for('login'))
        
    url = request.form.get("url", "").strip()
    
    if not url or not is_valid_domain(url):
        flash("❌ Please enter a valid URL (e.g., https://example.com)", "error")
        return redirect(url_for('index'))

    try:
        app.logger.info(f"Checking URL: {url}")

        # Feature extraction
        features = extract_features(url)
        if features is None or not isinstance(features, (list, np.ndarray)):
            features = np.zeros(100)
            app.logger.warning("Feature extraction failed, using zeros")

        features = np.array(features, dtype=np.float32).reshape(1, -1)

        # Model predictions
        predictions = {}
        if models:
            predictions = {
                "Isolation Forest": "Phishing" if models['isolation_forest'].predict(features)[0] == -1 else "Legitimate",
                "One-Class SVM": "Phishing" if models['one_class_svm'].predict(features)[0] == -1 else "Legitimate",
                "K-Means": "Phishing" if models['k_means'].predict(features)[0] == 1 else "Legitimate",
                "Autoencoder": "Phishing" if models['autoencoder'](torch.tensor(features)).sum().item() > 0.5 else "Legitimate",
                "GAN": "Phishing" if models['gan'](torch.tensor(features)).sum().item() > 0.5 else "Legitimate",
                "BERT": predict_phishing(url) or "Unknown",
                "GNN": "Phishing"  # Placeholder
            }
        else:
            app.logger.warning("No models loaded, skipping predictions")
            predictions = {model: "Unknown" for model in ["Isolation Forest", "One-Class SVM", "K-Means", "Autoencoder", "GAN", "BERT", "GNN"]}

        # Additional checks
        domain_analysis = "Unavailable"
        try:
            domain_analysis = str(whois_lib.whois(url))[:500] + "..." if whois_lib.whois(url) else "Unavailable"
        except Exception as e:
            app.logger.warning(f"WHOIS Lookup Failed: {e}")

        safe_browsing_result = "Unknown"
        if os.getenv("GOOGLE_SAFE_BROWSING_API_KEY"):
            try:
                safe_browsing_result = check_url_google_safe_browsing(url) or "Unknown"
            except Exception as e:
                app.logger.warning(f"Safe Browsing API Failed: {e}")
        else:
            app.logger.info("Google Safe Browsing API key not set, skipping check")

        ssl_valid, days_to_expire, issuer = get_ssl_info(url)
        ssl_info = {
            "is_valid": "Valid" if ssl_valid else "Invalid",
            "days_to_expire": days_to_expire if days_to_expire >= 0 else "N/A",
            "issuer": issuer
        }

        # Prepare results
        results = {
            "url": url,
            "google_safe_browsing": safe_browsing_result,
            "whois_dns": domain_analysis,
            "ssl_info": ssl_info,
            "final_decision": get_final_result(predictions),
            **{model.lower().replace(" ", "_"): result for model, result in predictions.items()}
        }

        return render_template("index.html", results=results, user_name=session.get('user_name'))

    except Exception as e:
        app.logger.error(f"URL check error: {e}")
        flash(f"An error occurred while checking the URL: {str(e)}", "error")
        return redirect(url_for('index'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        name = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()

        if not all([name, email, password]):
            flash("❌ All fields are required!", "error")
            return redirect(url_for('register'))

        conn = get_db_connection()
        if not conn:
            flash('❌ Database connection failed!', 'error')
            return redirect(url_for('register'))

        try:
            with conn.cursor() as cursor:
                cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
                if cursor.fetchone():
                    flash('⚠️ Email already registered! Please log in.', 'error')
                    return redirect(url_for('login'))

                hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
                cursor.execute(
                    "INSERT INTO users (name, email, password) VALUES (%s, %s, %s) RETURNING id",
                    (name, email, hashed_password)
                )
                user_id = cursor.fetchone()[0]
                conn.commit()
                
                session['user_id'] = user_id
                session['user_name'] = name
                flash('✅ Registration successful!', 'success')
                return redirect(url_for('index'))
                
        except Exception as e:
            conn.rollback()
            flash(f"❌ Error: {str(e)}", 'error')
        finally:
            conn.close()

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()

        if not email or not password:
            flash('❌ Email and Password are required!', 'error')
            return redirect(url_for('login'))

        conn = get_db_connection()
        if not conn:
            flash('❌ Database connection failed!', 'error')
            return redirect(url_for('login'))

        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT id, name, password FROM users WHERE email = %s",
                    (email,)
                )
                user = cursor.fetchone()
                
                if user and check_password_hash(user[2], password):
                    session.clear()
                    session['user_id'] = user[0]
                    session['user_name'] = user[1]
                    session.modified = True
                    
                    flash('✅ Login successful!', 'success')
                    return redirect(url_for('index'))
                
                flash('❌ Invalid email or password!', 'error')
        except Exception as e:
            flash(f"❌ Error: {str(e)}", 'error')
        finally:
            conn.close()

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('✅ You have been logged out.', 'success')
    return redirect(url_for('login'))

if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("FLASK_ENV", "development") == "development"
    ssl_context = None
    if os.getenv("FLASK_ENV") == "production":
        cert_path = os.getenv("SSL_CERT_PATH")
        key_path = os.getenv("SSL_KEY_PATH")
        if cert_path and key_path and os.path.exists(cert_path) and os.path.exists(key_path):
            ssl_context = (cert_path, key_path)
        else:
            app.logger.warning("SSL certificates not found, running without SSL")
    app.run(host='0.0.0.0', port=port, debug=debug, ssl_context=ssl_context)