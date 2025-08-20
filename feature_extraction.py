# import ssl
# import socket
# from datetime import datetime
# import numpy as np
# from urllib.parse import urlparse

# def get_ssl_info(url):
#     print(f"Attempting to fetch SSL info for: {url}")
#     try:
#         parsed_url = urlparse(url)
#         hostname = parsed_url.hostname if parsed_url.hostname else parsed_url.path.split("/")[0]
#         if not hostname:
#             raise ValueError("Invalid hostname extracted from URL")
#         print(f"Resolved hostname: {hostname}")

#         port = 443
#         context = ssl.create_default_context()
#         with socket.create_connection((hostname, port), timeout=10) as sock:
#             with context.wrap_socket(sock, server_hostname=hostname) as ssock:
#                 cert = ssock.getpeercert()
#                 print(f"Certificate fetched successfully for {hostname}")

#         expiry_date_str = cert['notAfter']
#         expiry_date = datetime.strptime(expiry_date_str, "%b %d %H:%M:%S %Y GMT")
#         days_to_expire = (expiry_date - datetime.utcnow()).days
#         issuer = dict(x[0] for x in cert['issuer'])['organizationName']
#         is_valid = days_to_expire > 0

#         print(f"SSL Info - Valid: {is_valid}, Days to Expire: {days_to_expire}, Issuer: {issuer}")
#         return is_valid, days_to_expire, issuer

#     except (socket.gaierror, ValueError, ssl.SSLError, socket.timeout) as e:
#         print(f"⚠️ SSL  for {url}: {e}")
#         return False, -1, "Unknown"

# def extract_features(url):
#     """
#     Extract numerical features from the URL, including SSL certificate info.
#     Ensure the output is a fixed-length list (e.g., 100 features).
#     """
#     features = [
#         len(url),  # Length of URL
#         url.count('.'),  # Number of dots in the URL
#         url.count('/'),  # Number of slashes
#         1 if "https" in url.lower() else 0,  # HTTPS presence
#     ]

#     # Add SSL certificate features
#     ssl_valid, days_to_expire, issuer = get_ssl_info(url)
#     features.extend([
#         1 if ssl_valid else 0,  # Is SSL certificate valid?
#         days_to_expire if days_to_expire >= 0 else 0,  # Days until expiration (0 if invalid/failed)
#         len(issuer) if issuer != "Unknown" else 0  # Length of issuer name as a simple numerical feature
#     ])

#     # Pad with zeros to reach 100 features
#     while len(features) < 100:
#         features.append(0)

#     return features  # Returns exactly 100 features

import ssl
import socket
from datetime import datetime
import numpy as np
from urllib.parse import urlparse

def get_ssl_info(url):
    """
    Fetch SSL certificate information for a given URL.
    Returns (is_valid, days_to_expire, issuer) with fallback values on failure.
    """
    print(f"Attempting to fetch SSL info for: {url}")
    try:
        # Ensure URL has a scheme, default to https://
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        parsed_url = urlparse(url)
        hostname = parsed_url.hostname
        if not hostname or hostname in ['phishing', 'legitimate']:  # Reject invalid hostnames
            raise ValueError(f"Invalid or unresolvable hostname: {hostname}")

        print(f"Resolved hostname: {hostname}")

        # Set a reasonable timeout
        port = 443
        context = ssl.create_default_context()
        with socket.create_connection((hostname, port), timeout=10) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                print(f"Certificate fetched successfully for {hostname}")

        expiry_date_str = cert['notAfter']
        expiry_date = datetime.strptime(expiry_date_str, "%b %d %H:%M:%S %Y GMT")
        days_to_expire = (expiry_date - datetime.utcnow()).days
        issuer = dict(x[0] for x in cert['issuer']).get('organizationName', 'Unknown')
        is_valid = days_to_expire > 0

        print(f"SSL Info - Valid: {is_valid}, Days to Expire: {days_to_expire}, Issuer: {issuer}")
        return is_valid, days_to_expire, issuer

    except (socket.gaierror, ValueError) as e:  # DNS resolution or invalid hostname
        print(f"👣 SSL Info (DNS/Hostname) for {url}: {e}")
        return False, -1, "Unknown"
    except (ssl.SSLError, socket.timeout) as e:  # SSL handshake or timeout
        print(f"👣 SSL Info (SSL/Timeout) for {url}: {e}")
        return False, -1, "Unknown"
    except Exception as e:  # Catch-all for unexpected errors
        print(f"👣 SSL Info (Unexpected) for {url}: {e}")
        return False, -1, "Unknown"

def extract_features(url):
    """
    Extract numerical features from the URL, including SSL certificate info.
    Returns a fixed-length list of 100 features.
    """
    features = [
        len(url),  # Length of URL
        url.count('.'),  # Number of dots in the URL
        url.count('/'),  # Number of slashes
        1 if "https" in url.lower() else 0,  # HTTPS presence
    ]

    # Add SSL certificate features
    ssl_valid, days_to_expire, issuer = get_ssl_info(url)
    features.extend([
        1 if ssl_valid else 0,  # Is SSL certificate valid?
        max(0, days_to_expire) if days_to_expire >= 0 else 0,  # Days until expiration (non-negative)
        len(issuer) if issuer != "Unknown" else 0  # Length of issuer name as a simple numerical feature
    ])

    # Pad with zeros to reach 100 features
    while len(features) < 100:
        features.append(0)

    return np.array(features, dtype=np.float32)  # Ensure numpy array with float32 type

# Example usage (optional, for testing)
if __name__ == "__main__":
    test_url = "https://example.com"
    features = extract_features(test_url)
    print(f"Extracted features shape: {features.shape}, Features: {features}")