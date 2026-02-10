import urllib.request
import urllib.parse
import sys

url = 'http://127.0.0.1:5000/predict'
data = {
    'variety': 'Bourbon',
    'altitude': '1500', 
    'processing_method': 'Washed / Wet'
}

encoded_data = urllib.parse.urlencode(data).encode('utf-8')
req = urllib.request.Request(url, data=encoded_data, method='POST')

try:
    with urllib.request.urlopen(req) as response:
        status = response.getcode()
        body = response.read().decode('utf-8')
        
        print(f"Status Code: {status}")
        
        if status == 200:
            expected_keys = ['Aroma', 'Flavor', 'Aftertaste', 'Acidity', 'Body', 'Balance']
            missing = [key for key in expected_keys if key not in body]
            
            if not missing:
                print("SUCCESS: All prediction keys found in response.")
                # Extract some values to be sure
                import re
                for key in expected_keys:
                    match = re.search(f'<div class="score-label">{key}</div>\\s*<div class="score-value">([0-9.]+)</div>', body, re.IGNORECASE)
                    if match:
                        print(f"  {key}: {match.group(1)}")
                    else:
                        print(f"  {key}: Found label but value extraction failed pattern match")
            else:
                print(f"FAILURE: Missing keys in response: {missing}")
                print("Response snippet:", body[:500])
        else:
            print("FAILURE: Status code is not 200")

except Exception as e:
    print(f"ERROR: {e}")
