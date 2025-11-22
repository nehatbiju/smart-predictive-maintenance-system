from twilio.rest import Client

# Twilio credentials
account_sid = "replace_with_your_account_sid"
auth_token = "replace_with_your_auth_token"

# Initialize Twilio client
client = Client(account_sid, auth_token)

# WhatsApp numbers
TWILIO_WHATSAPP = " "   # Twilio sandbox number
MY_WHATSAPP = " "      # Your verified WhatsApp number

# Send a message
message = client.messages.create(
    from_=TWILIO_WHATSAPP,
    body="Hello 👋, this is a test WhatsApp message from Twilio!",
    to=MY_WHATSAPP
)

print("Message sent successfully! SID:", message.sid)
