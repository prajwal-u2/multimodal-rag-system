import base64
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class Generator:
    def __init__(self, model="gpt-4o"):
        self.model = model
        self.client = OpenAI()  # reads OPENAI_API_KEY from environment

    def _encode_image(self, image_path):
        # convert image to base64 so it can be sent in the API request
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def generate(self, query, chunks):
        system_prompt = (
            "You are a helpful assistant answering questions about computer networking. "
            "Use only the context provided by the user to answer the question. "
            "If the answer is not in the context, say 'I don't have enough information to answer this.'"
        )

        # build user message content - question + text context + images
        content = []

        text_context = f"Question: {query}\n\nContext:\n"
        for chunk in chunks:
            if chunk["type"] == "text":
                text_context += f"\n[Source: {chunk['file']} | Page {chunk['page']}]\n"
                text_context += chunk["content"] + "\n"

        content.append({"type": "text", "text": text_context})

        # 2 blocks per image - metadata text label + actual image
        for chunk in chunks:
            if chunk["type"] == "image":
                encoded = self._encode_image(chunk["content"])
                content.append({
                    "type": "text",
                    "text": f"[Slide: {chunk['file']} | Page {chunk['page']}]"
                })
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{encoded}",
                        "detail": "low",
                    }
                })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content}
            ]
        )

        return response.choices[0].message.content
