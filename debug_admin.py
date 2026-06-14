from app import app
from models import db, Admin

print("🔄 Resetting Admin Account (Force Reset)...\n")

with app.app_context():
    # Delete existing admin
    Admin.query.filter_by(username='admin').delete()
    db.session.commit()
    
    # Create fresh admin with known password
    admin = Admin(username='admin')
    admin.set_password('admin123')
    db.session.add(admin)
    db.session.commit()
    
    print("✅ ADMIN ACCOUNT SUCCESSFULLY RESET!")
    print("=====================================")
    print("Username : admin")
    print("Password : admin123")
    print("=====================================")
    print("\nNow go to: http://127.0.0.1:5000/admin/login")
    print("Use exactly these credentials.")