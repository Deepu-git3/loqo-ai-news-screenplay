import google.generativeai as genai

genai.configure(api_key="AIzaSyAb90xPic9Zcr3rz453_iqPmkYZOva2f10")

for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(m.name)