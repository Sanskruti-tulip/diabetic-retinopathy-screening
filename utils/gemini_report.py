
from google import genai


def generate_dr_report(predicted_class, confidence, language, api_key):

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are an educational diabetic retinopathy screening assistant.

The AI classification model produced:
Predicted class: {predicted_class}
Model confidence score: {confidence:.2f}%

Generate a clear, accurate educational screening report in {language}.

Use these four sections:

1. Predicted Category
2. General Meaning of the Predicted Category
3. Recommended Next Steps
4. Medical Safety Disclaimer

STRICT MEDICAL SAFETY RULES:

- Use exactly this predicted class: {predicted_class}.
- Never change, rename, or add a subtype to the predicted class.
- Describe it only as the AI model's predicted category.
- Never claim that retinal blood vessels are healthy or unhealthy.
- Never claim that specific retinal abnormalities were observed or absent.
- Never claim that diabetic retinopathy is confirmed or ruled out.
- Explain that this is an AI classification based on image patterns.
- Explain that model confidence is not a medical probability.
- Recommend confirmation by a qualified eye-care professional.
- Do not invent patient information or clinical findings.
- Clearly state that this tool is for educational screening, NOT diagnosis.

LANGUAGE RULES:

- English: Use natural, professional English.
- Marathi: Use fluent, natural Marathi. Avoid unnecessary English words.
  Keep the supplied predicted class unchanged.
- Hindi: Use fluent, natural Hindi. Avoid unnecessary English words.
  Keep the supplied predicted class unchanged.

Keep the report concise, well-formatted, and easy to understand.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text
