from pyngrok import ngrok

# Create tunnel to Streamlit app running on localhost:3000
public_url = ngrok.connect(3000)
print(f"Public URL: {public_url}")
print("Keep this script running to maintain the tunnel")

# Keep the tunnel active
ngrok_process = ngrok.get_ngrok_process()
ngrok_process.proc.wait()
