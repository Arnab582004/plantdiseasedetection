from flask import Flask, jsonify
import json

app = Flask(__name__)

@app.route("/get-grid")
def get_grid():
    with open("grid_map.json", "r") as f:
        grid_data = json.load(f)
    return jsonify(grid_data)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
