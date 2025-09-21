import requests
from bs4 import BeautifulSoup

url = "https://en.wikipedia.org/wiki/Eiffel_Tower"
response = requests.get(url)
soup = BeautifulSoup(response.text, 'html.parser')

# Find the infobox containing the height information
infobox = soup.find('table', {'class': 'infobox'})

if infobox:
    # Look for a row that contains "Height" or similar text
    height_row = infobox.find('tr', string=lambda text: 'Height' in text or 'tallest' in text)
    
    if height_row:
        # Extract the height value from the row
        height_info = height_row.find_next_sibling('td').text.strip()
        print(height_info)
    else:
        print("Could not find the height information on the page.")
else:
    print("Could not find the infobox on the page.")