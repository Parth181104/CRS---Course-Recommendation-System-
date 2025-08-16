# CRS - Course Recommendation System

A comprehensive AI-powered web application that provides personalized career recommendations based on academic performance and personal preferences.

## 🌟 Features

### Core Features
- **AI-Powered Analysis**: Advanced machine learning algorithms analyze academic performance and preferences
- **Personalized Recommendations**: Get career suggestions with confidence scores
- **User Authentication**: Secure registration and login system
- **Profile Management**: Save and update academic profiles
- **Progress Tracking**: Track recommendation history over time
- **Professional UI**: Modern, responsive design with intuitive navigation

### Pages & Functionality
- **Home Page**: Landing page with feature overview and quick recommendation form
- **Registration**: User account creation with password validation
- **Login**: Secure authentication system
- **Dashboard**: User dashboard with statistics and latest recommendations
- **Profile**: Academic profile management with detailed form
- **About**: Information about the system and how it works
- **Contact**: Contact form with FAQ section

## 🚀 Technology Stack

- **Backend**: Python Flask
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **Database**: SQLite with SQLAlchemy
- **Machine Learning**: Scikit-learn, Random Forest Classifier
- **Data Processing**: Pandas, NumPy
- **Security**: Werkzeug password hashing

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd course_recommender
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Access the application**
   - Open your browser and go to `http://localhost:5000`
   - The application will automatically initialize the database and train the model

## 📊 Data Integration

The system automatically integrates with `student-scores.csv` file:
- If the file exists, it will be used for training
- If not found, the system generates sample data
- Supports multiple CSV formats with automatic column detection
- Handles both complete datasets (with personal info) and academic-only data

## 🎯 How It Works

1. **Data Collection**: Users input their academic scores and personal information
2. **Feature Engineering**: The system calculates total scores, averages, and derived features
3. **ML Analysis**: Random Forest algorithm analyzes the data patterns
4. **Recommendation Generation**: Provides top 5 career recommendations with confidence scores
5. **History Tracking**: Saves recommendations for progress monitoring

## 📁 Project Structure

```
course_recommender/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── student-scores.csv    # Training data (auto-generated if missing)
├── crs_database.db       # SQLite database (auto-created)
├── Models/               # Trained ML models
│   ├── model.pkl        # Random Forest model
│   └── scaler.pkl       # Feature scaler
└── templates/           # HTML templates
    ├── index.html       # Home page
    ├── register.html    # Registration page
    ├── login.html       # Login page
    ├── dashboard.html   # User dashboard
    ├── profile.html     # Profile management
    ├── about.html       # About page
    └── contact.html     # Contact page
```

## 🔧 Configuration

### Environment Variables
- `FLASK_SECRET_KEY`: Secret key for session management (default: 'crs_secret_key_2024')

### Database
- SQLite database is automatically created on first run
- Tables: users, user_profiles, recommendations

### Model Training
- Model is automatically trained on startup if not found
- Uses SMOTE for handling class imbalance
- Supports retraining via web interface

## 🎨 UI/UX Features

- **Responsive Design**: Works on desktop, tablet, and mobile
- **Modern Interface**: Clean, professional design with gradients and animations
- **Interactive Elements**: Hover effects, form validation, progress indicators
- **Accessibility**: Proper ARIA labels and semantic HTML
- **Flash Messages**: User feedback for actions and errors

## 🔒 Security Features

- **Password Hashing**: Secure password storage using Werkzeug
- **Session Management**: Flask session-based authentication
- **Input Validation**: Client and server-side form validation
- **SQL Injection Protection**: Parameterized queries
- **CSRF Protection**: Built-in Flask CSRF protection

## 📈 Career Paths Supported

The system can recommend from 17 different career paths:
- Software Engineer
- Doctor
- Lawyer
- Government Officer
- Artist
- Teacher
- Business Owner
- Scientist
- Banker
- Writer
- Accountant
- Designer
- Construction Engineer
- Game Developer
- Stock Investor
- Real Estate Developer
- Unknown (for edge cases)

## 🧪 Academic Subjects Analyzed

- Mathematics
- History
- Physics
- Chemistry
- Biology
- English
- Geography

## 📝 API Endpoints

- `GET /` - Home page
- `GET/POST /register` - User registration
- `GET/POST /login` - User authentication
- `GET /logout` - User logout
- `GET /dashboard` - User dashboard
- `GET/POST /profile` - Profile management
- `GET /about` - About page
- `GET/POST /contact` - Contact form
- `POST /train` - Retrain ML model
- `POST /recommend` - Get career recommendations
- `GET /health` - System health check

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For support and questions:
- Email: support@crs-system.com
- Check the FAQ section on the Contact page
- Create an issue in the repository

## 🔄 Updates

### Version 2.0 (Current)
- Added user authentication system
- Implemented dashboard and profile management
- Created About and Contact pages
- Enhanced UI with professional design
- Added database integration
- Improved data handling and CSV integration

### Version 1.0
- Basic recommendation system
- Simple web interface
- ML model training

## 🎯 Future Enhancements

- Email notifications
- Advanced analytics dashboard
- Multiple language support
- Mobile app development
- Integration with educational institutions
- Advanced ML models (Deep Learning)
- Real-time collaboration features
