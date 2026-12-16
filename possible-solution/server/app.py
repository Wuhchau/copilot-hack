# Create a base Flask server

import pickle
from functools import lru_cache

from flask import Flask, request, jsonify

app = Flask(__name__)

# Enable cors
@app.after_request
def after_request(response):
    """
    Enable CORS
    """
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    return response


# Load model from pickle file
model = pickle.load(open('model.pkl', 'rb'))

# Model takes two parameters - day of week and airport id, then returns a prediction of flight delay
@lru_cache(maxsize=490)
def predict_delay(day_of_week, airport_id):
    certainty, delay = model.predict_proba([[day_of_week, airport_id]])[0]
    return float(certainty), float(delay)


@app.route('/predict', methods=['GET'])
def predict():
    """
    Takes two parameters - day of week and airport id, then returns a prediction of flight delay
    """
    try:
        day_of_week = int(request.args['day_of_week'])
        airport_id = int(request.args['airport_id'])
    except (KeyError, TypeError, ValueError):
        return jsonify({'error': 'day_of_week and airport_id are required integers'}), 400

    certainty, delay = predict_delay(day_of_week, airport_id)
    return jsonify({'certainty': certainty, 'delay': delay})

# Create a new route called airports with method of get
@app.route('/airports', methods=['GET'])
def airports():
    # Load airports from csv file
    airports = open('airports.csv', 'r').readlines()

    # Remove first line of airports
    airports.pop(0)

    # Create list with dictionary of airports
    # First value is id, second is name
    # Convert id to integer
    # Remove last character from name
    airports = [{'id': int(airport.split(',')[0]), 'name': airport.split(',')[1][:-1]} for airport in airports]
    # Sort by name
    airports = sorted(airports, key=lambda k: k['name'])

    return jsonify(airports)

if __name__ == '__main__':
    app.run(debug=True)