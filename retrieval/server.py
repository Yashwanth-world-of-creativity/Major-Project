from flask import Flask
from flask import request
from flask import jsonify
from flask_cors import CORS


from recommendation_engine import (
    generate_recommendations
)

# =========================================================
# APP
# =========================================================

app = Flask(__name__)
app = Flask(__name__)

CORS(app)

# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/")
def home():

    return jsonify({
        "status": "online",
        "message": "Reimagine Search API Running"
    })

# =========================================================
# SEARCH ENDPOINT
# =========================================================

# Modify the /search endpoint to include all stats
@app.route("/search", methods=["POST"])
def search():
    try:
        data = request.get_json()
        query = data.get("query")

        if not query:
            return jsonify({
                "success": False,
                "message": "Query is required"
            }), 400

        recommendations = generate_recommendations(query=query)

        return jsonify({
            "success": True,
            "query": query,
            "count": len(recommendations),
            "results": recommendations
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=True
    )