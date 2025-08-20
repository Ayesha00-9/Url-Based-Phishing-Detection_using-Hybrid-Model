import whois
import dns.resolver
import socket

def get_whois_info(domain):
    try:
        w = whois.whois(domain)
        return {
            "domain_name": w.domain_name,
            "registrar": w.registrar,
            "creation_date": str(w.creation_date),
            "expiration_date": str(w.expiration_date),
            "updated_date": str(w.updated_date),
            "status": w.status
        }
    except Exception:
        return {"error": "WHOIS data not available"}

def get_dns_info(domain):
    dns_info = {}
    try:
        answers = dns.resolver.resolve(domain, 'A')
        dns_info["IP Addresses"] = [answer.to_text() for answer in answers]
    except Exception:
        dns_info["IP Addresses"] = "Could not resolve"

    try:
        mx_records = dns.resolver.resolve(domain, 'MX')
        dns_info["Mail Servers"] = [mx.exchange.to_text() for mx in mx_records]
    except Exception:
        dns_info["Mail Servers"] = "No MX records"

    try:
        ns_records = dns.resolver.resolve(domain, 'NS')
        dns_info["Name Servers"] = [ns.to_text() for ns in ns_records]
    except Exception:
        dns_info["Name Servers"] = "No NS records"

    return dns_info

def analyze_domain(url):
    domain = url.split("//")[-1].split("/")[0]  # Extract domain from URL
    whois_data = get_whois_info(domain)
    dns_data = get_dns_info(domain)
    return {"whois": whois_data, "dns": dns_data}
