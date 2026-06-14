import uuid
import time

# Mock payment gateway (simulates Razorpay/Stripe for demo)
# In production, use real Razorpay API:
# pip install razorpay
# import razorpay

class MockPaymentGateway:
    """Simulates payment processing for demo purposes."""
    
    @staticmethod
    def create_order(amount, currency="INR"):
        """Create a payment order"""
        order_id = f"order_{uuid.uuid4().hex[:12]}"
        return {
            "order_id": order_id,
            "amount": int(amount * 100),  # Amount in paise
            "currency": currency,
            "status": "created",
            "timestamp": time.time()
        }
    
    @staticmethod
    def verify_payment(order_id, payment_id):
        """Verify a payment (in production, verify signature)"""
        # In real Razorpay: 
        # razorpay_client.utility.verify_payment_signature(...)
        return {
            "verified": True,
            "order_id": order_id,
            "payment_id": payment_id,
            "status": "captured"
        }
    
    @staticmethod
    def refund(payment_id, amount):
        """Process refund"""
        return {
            "refund_id": f"rfnd_{uuid.uuid4().hex[:12]}",
            "payment_id": payment_id,
            "amount": int(amount * 100),
            "status": "processed"
        }


# Initialize gateway
payment_gateway = MockPaymentGateway()