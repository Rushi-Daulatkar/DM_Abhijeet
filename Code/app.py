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
    """Get course recommendations using GROQ AI based on dataset analysis"""
    try:
        data = request.json

        # Get user profile
        user_interests = data.get('interests', '').split(',')
        user_interests = [i.strip() for i in user_interests if i.strip()]

        user_skills = data.get('skills', '').split(',')
        user_skills = [s.strip() for s in user_skills if s.strip()]

        skill_level = data.get('skill_level', 'Beginner')
        career_goal = data.get('career_goal', '')
        budget = data.get('budget', '0-50')
        duration = data.get('duration', '12 weeks')
        learning_style = data.get('learning_style', 'Video')

        # Find similar students in dataset
        similar_students = df.copy()

        # Filter by skill level
        similar_students = similar_students[similar_students['skill_level'] == skill_level]

        # Filter by career goal (if exact match exists)
        if career_goal and career_goal in df['career_goal'].values:
            career_matches = similar_students[similar_students['career_goal'] == career_goal]
            if len(career_matches) > 0:
                similar_students = career_matches

        # Get top 10 similar students
        similar_students_top = similar_students.head(10)

        # Build detailed student profiles
        student_profiles = []
        for idx, student in similar_students_top.iterrows():
            profile = f"""
Student: {student['name']} (ID: {student['student_id']})
  - Age: {student['age']}
  - Interests: {student['interests']}
  - Current Skills: {student['current_skills']}
  - Skill Level: {student['skill_level']}
  - Career Goal: {student['career_goal']}
  - Learning Style: {student['learning_style']}
  - Budget: ${student['budget']}
  - Duration: {student['preferred_course_duration']}"""
            student_profiles.append(profile)

        students_detail = "\n".join(student_profiles[:5])

        # Create enhanced prompt with actual student details
        prompt = f"""You are an expert course recommendation AI. Based on the user's profile and REAL STUDENTS from our database with similar profiles, recommend 5 specific online courses.

USER PROFILE:
- Interests: {', '.join(user_interests)}
- Current Skills: {', '.join(user_skills)}
- Skill Level: {skill_level}
- Career Goal: {career_goal}
- Budget: ${budget}
- Preferred Duration: {duration}
- Learning Style: {learning_style}

SIMILAR STUDENTS FROM OUR DATABASE (Top 5):
{students_detail}

DATASET STATISTICS:
- Total students analyzed: {len(similar_students)}
- Students with same skill level ({skill_level}): {len(similar_students)}
- Students with same career goal ({career_goal}): {len(df[df['career_goal'] == career_goal])}

Based on this user profile and what these REAL students in our database are learning, recommend 5 specific online courses that:
1. Match their skill level ({skill_level})
2. Align with their interests ({', '.join(user_interests)})
3. Fit their budget (${budget})
4. Help achieve their career goal ({career_goal})

Format each recommendation as:

COURSE 1:
Title: [Specific Course Name]
Platform: [Coursera/Udemy/edX/Pluralsight/etc.]
Price: [Actual price or "Free"]
Duration: [Actual duration]
Level: {skill_level}
Skills You'll Learn: [List 3-4 specific skills]
Why Recommended: [Explain why this matches their profile and mention which similar students would benefit from this]

COURSE 2:
...

Make recommendations highly specific and actionable."""

        # Call GROQ API
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful course recommendation assistant that provides personalized learning paths based on real student data analysis. Always provide specific, real courses that exist on major platforms."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=0.7,
            max_tokens=3000
        )

        recommendations = chat_completion.choices[0].message.content

        # Add detailed dataset insights with actual student names
        insights = f"""\n\n{'='*60}
=== SIMILAR STUDENTS FROM OUR DATABASE ===
{'='*60}

We found {len(similar_students_top)} students with similar profiles to yours:

"""

        for i, (idx, student) in enumerate(similar_students_top.iterrows(), 1):
            insights += f"""
{i}. {student['name']} ({student['student_id']})
   Age: {student['age']} | Skill Level: {student['skill_level']}
   Interests: {student['interests']}
   Skills: {student['current_skills']}
   Career Goal: {student['career_goal']}
   Preferences: {student['learning_style']} learning, {student['preferred_course_duration']}, Budget: ${student['budget']}
   ---
"""

        insights += f"""
{'='*60}
DATABASE SUMMARY:
{'='*60}
Total Students Analyzed: {len(df)}
Students at {skill_level} Level: {len(df[df['skill_level'] == skill_level])}
Students Pursuing {career_goal}: {len(df[df['career_goal'] == career_goal])}

These recommendations are based on successful learning paths of real students
in our database with similar skills, interests, and career goals.
{'='*60}
"""

        final_recommendations = recommendations + insights

        return jsonify({
            'success': True,
            'recommendations': final_recommendations,
            'similar_students_count': len(similar_students_top)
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
