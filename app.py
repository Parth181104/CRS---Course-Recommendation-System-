from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import warnings
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
warnings.filterwarnings("ignore")

app = Flask(__name__)
app.secret_key = 'crs_secret_key_2024'  # Change this in production

# Global variables for model and scaler
model = None
scaler = None
class_names = ['Lawyer', 'Doctor', 'Government Officer', 'Artist', 'Unknown',
               'Software Engineer', 'Teacher', 'Business Owner', 'Scientist',
               'Banker', 'Writer', 'Accountant', 'Designer',
               'Construction Engineer', 'Game Developer', 'Stock Investor',
               'Real Estate Developer']

def init_db():
    """Initialize the database with users table"""
    conn = sqlite3.connect('crs_database.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            gender TEXT,
            part_time_job BOOLEAN,
            absence_days INTEGER,
            extracurricular_activities BOOLEAN,
            weekly_self_study_hours INTEGER,
            math_score INTEGER,
            history_score INTEGER,
            physics_score INTEGER,
            chemistry_score INTEGER,
            biology_score INTEGER,
            english_score INTEGER,
            geography_score INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            career_1 TEXT,
            career_1_prob REAL,
            career_2 TEXT,
            career_2_prob REAL,
            career_3 TEXT,
            career_3_prob REAL,
            career_4 TEXT,
            career_4_prob REAL,
            career_5 TEXT,
            career_5_prob REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()

def get_db_connection():
    """Get database connection"""
    conn = sqlite3.connect('crs_database.db')
    conn.row_factory = sqlite3.Row
    return conn

def generate_sample_data():
    """Generate sample student data for training the model"""
    np.random.seed(42)
    n_samples = 1000
    
    # Generate random data
    data = {
        'gender': np.random.choice(['male', 'female'], n_samples),
        'part_time_job': np.random.choice([True, False], n_samples),
        'absence_days': np.random.randint(0, 21, n_samples),
        'extracurricular_activities': np.random.choice([True, False], n_samples),
        'weekly_self_study_hours': np.random.randint(1, 21, n_samples),
        'math_score': np.random.randint(30, 101, n_samples),
        'history_score': np.random.randint(30, 101, n_samples),
        'physics_score': np.random.randint(30, 101, n_samples),
        'chemistry_score': np.random.randint(30, 101, n_samples),
        'biology_score': np.random.randint(30, 101, n_samples),
        'english_score': np.random.randint(30, 101, n_samples),
        'geography_score': np.random.randint(30, 101, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create derived features
    df["total_Score"] = df["math_score"] + df["history_score"] + df["physics_score"] + \
                       df["chemistry_score"] + df["biology_score"] + df["english_score"] + df["geography_score"]
    df["average_Score"] = df["total_Score"] / 7
    
    # Create career aspirations based on scores (simplified logic)
    def assign_career(row):
        if row['math_score'] > 85 and row['physics_score'] > 80:
            return 'Software Engineer'
        elif row['biology_score'] > 85 and row['chemistry_score'] > 80:
            return 'Doctor'
        elif row['english_score'] > 85 and row['history_score'] > 80:
            return 'Lawyer'
        elif row['math_score'] > 80 and row['physics_score'] > 75:
            return 'Scientist'
        elif row['english_score'] > 80:
            return 'Writer'
        elif row['math_score'] > 75:
            return 'Accountant'
        else:
            return np.random.choice(class_names)
    
    df['career_aspiration'] = df.apply(assign_career, axis=1)
    
    return df

def train_model():
    """Train the recommendation model"""
    global model, scaler
    
    # Generate or load data
    if os.path.exists('student-scores.csv'):
        df = pd.read_csv('student-scores.csv')
        # Check if the CSV has the expected columns
        expected_columns = ['id', 'first_name', 'last_name', 'email', 'gender', 'part_time_job', 
                           'absence_days', 'extracurricular_activities', 'weekly_self_study_hours',
                           'math_score', 'history_score', 'physics_score', 'chemistry_score', 
                           'biology_score', 'english_score', 'geography_score']
        
        # If CSV has the expected format, drop the personal info columns
        if all(col in df.columns for col in expected_columns):
            df.drop(columns=['id','first_name','last_name','email'], axis=1, inplace=True)
        # If CSV doesn't have personal info columns, use as is
        elif 'gender' in df.columns and 'math_score' in df.columns:
            pass  # Use the CSV as is
        else:
            # If CSV format is unexpected, generate new data
            df = generate_sample_data()
            df.to_csv('student-scores.csv', index=False)
    else:
        df = generate_sample_data()
        df.to_csv('student-scores.csv', index=False)
    
    # Create derived features (total_Score and average_Score)
    df["total_Score"] = df["math_score"] + df["history_score"] + df["physics_score"] + \
                       df["chemistry_score"] + df["biology_score"] + df["english_score"] + df["geography_score"]
    df["average_Score"] = df["total_Score"] / 7
    
    # Encode categorical variables
    gender_map = {'male': 0, 'female': 1}
    part_time_job_map = {False: 0, True: 1}
    extracurricular_activities_map = {False: 0, True: 1}
    career_aspiration_map = {name: idx for idx, name in enumerate(class_names)}
    
    df['gender'] = df['gender'].map(gender_map)
    df['part_time_job'] = df['part_time_job'].map(part_time_job_map)
    df['extracurricular_activities'] = df['extracurricular_activities'].map(extracurricular_activities_map)
    df['career_aspiration'] = df['career_aspiration'].map(career_aspiration_map)
    
    # Separate features and target
    X = df.drop('career_aspiration', axis=1)
    y = df['career_aspiration']
    
    # Apply SMOTE for balancing
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Save model and scaler
    os.makedirs('Models', exist_ok=True)
    pickle.dump(scaler, open("Models/scaler.pkl", 'wb'))
    pickle.dump(model, open("Models/model.pkl", 'wb'))
    
    return model, scaler

def load_model():
    """Load the trained model and scaler"""
    global model, scaler
    
    if os.path.exists('Models/model.pkl') and os.path.exists('Models/scaler.pkl'):
        model = pickle.load(open("Models/model.pkl", 'rb'))
        scaler = pickle.load(open("Models/scaler.pkl", 'rb'))
        return True
    return False

def add_user_data_to_csv(user_id, gender, part_time_job, absence_days, extracurricular_activities,
                         weekly_self_study_hours, math_score, history_score, physics_score,
                         chemistry_score, biology_score, english_score, geography_score):
    """Add new user data to student-scores.csv file"""
    try:
        # Get user information from database
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT username, email, full_name FROM users WHERE id = ?', (user_id,))
        user = cursor.fetchone()
        conn.close()
        
        if not user:
            return False
        
        # Create new data row
        new_data = {
            'id': user_id,
            'first_name': user['full_name'].split()[0] if user['full_name'] else 'User',
            'last_name': ' '.join(user['full_name'].split()[1:]) if user['full_name'] and len(user['full_name'].split()) > 1 else '',
            'email': user['email'],
            'gender': gender,
            'part_time_job': part_time_job,
            'absence_days': absence_days,
            'extracurricular_activities': extracurricular_activities,
            'weekly_self_study_hours': weekly_self_study_hours,
            'math_score': math_score,
            'history_score': history_score,
            'physics_score': physics_score,
            'chemistry_score': chemistry_score,
            'biology_score': biology_score,
            'english_score': english_score,
            'geography_score': geography_score
        }
        
        # Check if CSV file exists
        if os.path.exists('student-scores.csv'):
            # Read existing data
            df = pd.read_csv('student-scores.csv')
            
            # Check if user already exists in CSV (to avoid duplicates)
            if 'id' in df.columns and user_id in df['id'].values:
                # Update existing user data
                df.loc[df['id'] == user_id, list(new_data.keys())[1:]] = list(new_data.values())[1:]
                print(f"Updated existing user {user_id} in CSV")
            else:
                # Add new user data
                df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
                print(f"Added new user {user_id} to CSV")
        else:
            # Create new CSV file
            df = pd.DataFrame([new_data])
            print(f"Created new CSV file with user {user_id}")
        
        # Save updated CSV
        df.to_csv('student-scores.csv', index=False)
        print(f"CSV file updated successfully. Total records: {len(df)}")
        
        # Retrain model with new data
        print("Retraining model with updated data...")
        train_model()
        print("Model retraining completed")
        
        return True
        
    except Exception as e:
        print(f"Error adding user data to CSV: {e}")
        return False

def get_recommendations(gender, part_time_job, absence_days, extracurricular_activities,
                       weekly_self_study_hours, math_score, history_score, physics_score,
                       chemistry_score, biology_score, english_score, geography_score):
    """Get career recommendations based on input features"""
    
    if model is None or scaler is None:
        return [("Model not trained", 0.0)]
    
    # Calculate total and average scores
    total_Score = math_score + history_score + physics_score + chemistry_score + biology_score + english_score + geography_score
    average_Score = total_Score / 7
    
    # Encode categorical variables
    gender_encoded = 1 if gender.lower() == 'female' else 0
    part_time_job_encoded = 1 if part_time_job else 0
    extracurricular_activities_encoded = 1 if extracurricular_activities else 0
    
    # Create feature array
    feature_array = np.array([[gender_encoded, part_time_job_encoded, absence_days, extracurricular_activities_encoded,
                              weekly_self_study_hours, math_score, history_score, physics_score,
                              chemistry_score, biology_score, english_score, geography_score, total_Score, average_Score]])
    
    # Scale features
    scaled_features = scaler.transform(feature_array)
    
    # Predict using the model
    probabilities = model.predict_proba(scaled_features)
    
    # Get top five predicted classes along with their probabilities
    top_classes_idx = np.argsort(-probabilities[0])[:5]
    top_classes_names_probs = [(class_names[idx], round(probabilities[0][idx] * 100, 2)) for idx in top_classes_idx]
    
    return top_classes_names_probs

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        full_name = request.form['full_name']
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Check if user already exists
        cursor.execute('SELECT * FROM users WHERE username = ? OR email = ?', (username, email))
        if cursor.fetchone():
            flash('Username or email already exists!', 'error')
            conn.close()
            return render_template('register.html')
        
        # Create new user
        password_hash = generate_password_hash(password)
        cursor.execute('INSERT INTO users (username, email, password_hash, full_name) VALUES (?, ?, ?, ?)',
                      (username, email, password_hash, full_name))
        conn.commit()
        conn.close()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
        user = cursor.fetchone()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['full_name'] = user['full_name']
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get user's latest profile
    cursor.execute('SELECT * FROM user_profiles WHERE user_id = ? ORDER BY created_at DESC LIMIT 1', 
                  (session['user_id'],))
    profile = cursor.fetchone()
    
    # Get user's latest recommendations
    cursor.execute('SELECT * FROM recommendations WHERE user_id = ? ORDER BY created_at DESC LIMIT 1', 
                  (session['user_id'],))
    latest_recommendation = cursor.fetchone()
    
    # Get recommendation history
    cursor.execute('SELECT * FROM recommendations WHERE user_id = ? ORDER BY created_at DESC LIMIT 5', 
                  (session['user_id'],))
    recommendation_history = cursor.fetchall()
    
    conn.close()
    
    return render_template('dashboard.html', 
                         profile=profile, 
                         latest_recommendation=latest_recommendation,
                         recommendation_history=recommendation_history)

@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        # Extract form data
        gender = request.form['gender']
        part_time_job = request.form['part_time_job'] == 'true'
        absence_days = int(request.form['absence_days'])
        extracurricular_activities = request.form['extracurricular_activities'] == 'true'
        weekly_self_study_hours = int(request.form['weekly_self_study_hours'])
        math_score = int(request.form['math_score'])
        history_score = int(request.form['history_score'])
        physics_score = int(request.form['physics_score'])
        chemistry_score = int(request.form['chemistry_score'])
        biology_score = int(request.form['biology_score'])
        english_score = int(request.form['english_score'])
        geography_score = int(request.form['geography_score'])
        
        # Save profile data to database
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO user_profiles 
            (user_id, gender, part_time_job, absence_days, extracurricular_activities,
             weekly_self_study_hours, math_score, history_score, physics_score,
             chemistry_score, biology_score, english_score, geography_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session['user_id'],
            gender,
            part_time_job,
            absence_days,
            extracurricular_activities,
            weekly_self_study_hours,
            math_score,
            history_score,
            physics_score,
            chemistry_score,
            biology_score,
            english_score,
            geography_score
        ))
        
        conn.commit()
        conn.close()
        
        # Add user data to CSV file and retrain model
        success = add_user_data_to_csv(
            session['user_id'],
            gender,
            part_time_job,
            absence_days,
            extracurricular_activities,
            weekly_self_study_hours,
            math_score,
            history_score,
            physics_score,
            chemistry_score,
            biology_score,
            english_score,
            geography_score
        )
        
        if success:
            flash('Profile saved successfully! Your data has been added to our training dataset.', 'success')
        else:
            flash('Profile saved successfully! There was an issue updating the training data.', 'warning')
        
        return redirect(url_for('dashboard'))
    
    return render_template('profile.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/update_csv_data')
def update_csv_data():
    """Admin route to update CSV with all existing user profiles"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Get all user profiles
        cursor.execute('''
            SELECT up.*, u.username, u.email, u.full_name 
            FROM user_profiles up 
            JOIN users u ON up.user_id = u.id
        ''')
        profiles = cursor.fetchall()
        conn.close()
        
        updated_count = 0
        for profile in profiles:
            success = add_user_data_to_csv(
                profile['user_id'],
                profile['gender'],
                profile['part_time_job'],
                profile['absence_days'],
                profile['extracurricular_activities'],
                profile['weekly_self_study_hours'],
                profile['math_score'],
                profile['history_score'],
                profile['physics_score'],
                profile['chemistry_score'],
                profile['biology_score'],
                profile['english_score'],
                profile['geography_score']
            )
            if success:
                updated_count += 1
        
        flash(f'Successfully updated CSV with {updated_count} user profiles!', 'success')
        return redirect(url_for('dashboard'))
        
    except Exception as e:
        flash(f'Error updating CSV: {str(e)}', 'error')
        return redirect(url_for('dashboard'))

@app.route('/view_csv_data')
def view_csv_data():
    """Route to view current CSV data (for debugging)"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    try:
        if os.path.exists('student-scores.csv'):
            df = pd.read_csv('student-scores.csv')
            csv_info = {
                'total_records': len(df),
                'columns': list(df.columns),
                'sample_data': df.head(10).to_dict('records'),
                'file_size': f"{os.path.getsize('student-scores.csv') / 1024:.2f} KB"
            }
        else:
            csv_info = {
                'total_records': 0,
                'columns': [],
                'sample_data': [],
                'file_size': '0 KB'
            }
        
        return jsonify(csv_info)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        subject = request.form.get('subject')
        message = request.form.get('message')
        
        # In a real application, you would save this to a database or send an email
        # For now, we'll just flash a success message
        flash(f'Thank you for your message, {name}! We will get back to you soon.', 'success')
        return redirect(url_for('contact'))
    
    return render_template('contact.html')

@app.route('/train', methods=['POST'])
def train():
    try:
        train_model()
        return jsonify({'status': 'success', 'message': 'Model trained successfully!'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        data = request.get_json()
        
        # Validate input data
        required_fields = ['gender', 'part_time_job', 'absence_days', 'extracurricular_activities',
                          'weekly_self_study_hours', 'math_score', 'history_score', 'physics_score',
                          'chemistry_score', 'biology_score', 'english_score', 'geography_score']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'status': 'error', 'message': f'Missing field: {field}'})
        
        # Get recommendations
        recommendations = get_recommendations(
            gender=data['gender'],
            part_time_job=data['part_time_job'],
            absence_days=int(data['absence_days']),
            extracurricular_activities=data['extracurricular_activities'],
            weekly_self_study_hours=int(data['weekly_self_study_hours']),
            math_score=int(data['math_score']),
            history_score=int(data['history_score']),
            physics_score=int(data['physics_score']),
            chemistry_score=int(data['chemistry_score']),
            biology_score=int(data['biology_score']),
            english_score=int(data['english_score']),
            geography_score=int(data['geography_score'])
        )
        
        # Save recommendation to database if user is logged in
        if 'user_id' in session:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO recommendations 
                (user_id, career_1, career_1_prob, career_2, career_2_prob, career_3, career_3_prob,
                 career_4, career_4_prob, career_5, career_5_prob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session['user_id'],
                recommendations[0][0], recommendations[0][1],
                recommendations[1][0], recommendations[1][1],
                recommendations[2][0], recommendations[2][1],
                recommendations[3][0], recommendations[3][1],
                recommendations[4][0], recommendations[4][1]
            ))
            
            conn.commit()
            conn.close()
        
        return jsonify({
            'status': 'success',
            'recommendations': recommendations
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/health')
def health():
    model_loaded = load_model()
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded
    })

if __name__ == '__main__':
    # Initialize database
    init_db()
    
    # Try to load existing model, otherwise train a new one
    if not load_model():
        print("Training new model...")
        train_model()
        print("Model trained and saved!")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
