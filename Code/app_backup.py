import os
from flask import Flask, render_template, request, jsonify
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# Initialize GROQ client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load cleaned student data
df = pd.read_csv('../Data/student_course_preferences_cleaned.csv')

# Get unique values for filters
all_skills = set()
for skills_string in df['current_skills'].dropna():
    skills = skills_string.split(',')
    all_skills.update(skills)
all_skills = sorted(all_skills)

interests_list = set()
for interests_string in df['interests'].dropna():
    interests = interests_string.split(',')
    interests_list.update(interests)
interests_list = sorted(interests_list)

@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html', 
                         skills=all_skills,
                         interests=interests_list)

@app.route('/api/recommend', methods=['POST'])
def recommend():
    """Get course recommendations using GROQ AI"""
    try:
        data = request.json

        # Build context from student data
        student_interests = data.get('interests', '')
        student_skills = data.get('skills', '')
        skill_level = data.get('skill_level', 'Beginner')
        career_goal = data.get('career_goal', '')
        budget = data.get('budget', '0-50')
        duration = data.get('duration', '12 weeks')
        learning_style = data.get('learning_style', 'Video')

        # Create prompt for GROQ
        prompt = f"""You are an expert course recommendation AI assistant. Based on the student profile below, recommend 5 specific online courses with detailed information.

STUDENT PROFILE:
- Interests: {student_interests}
- Current Skills: {student_skills}
- Skill Level: {skill_level}
- Career Goal: {career_goal}
- Budget: ${budget}
- Preferred Duration: {duration}
- Learning Style: {learning_style}

Please provide 5 course recommendations in the following format:

COURSE 1:
Title: [Course Name]
Platform: [Coursera/Udemy/edX/etc.]
Price: [Price]
Duration: [Duration]
Level: [Beginner/Intermediate/Advanced]
Why Recommended: [2-3 sentences explaining why this course fits their profile]

COURSE 2:
...

Make sure the courses match their skill level, budget, interests, and career goals."""

        # Call GROQ API
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful course recommendation assistant that provides personalized learning path suggestions."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model=os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile"),
            temperature=0.7,
            max_tokens=2000
        )

        recommendations = chat_completion.choices[0].message.content

        return jsonify({
            'success': True,
            'recommendations': recommendations
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get dataset statistics"""
    stats = {
        'total_students': len(df),
        'skill_levels': df['skill_level'].value_counts().to_dict(),
        'popular_interests': df['interests'].value_counts().head(10).to_dict(),
        'career_goals': df['career_goal'].value_counts().to_dict()
    }
    return jsonify(stats)

if __name__ == '__main__':
    port = int(os.getenv('FLASK_PORT', 5000))
    app.run(debug=True, port=port)
