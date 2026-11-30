"""Serve the local warehouse replay API and built web app."""
import argparse
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .replay import ROOT, Scenario, replay

DIST = ROOT/"web/dist"


def scenario(query):
    values=parse_qs(query,keep_blank_values=True,strict_parsing=True,max_num_fields=6)
    if set(values)-{field.name for field in fields(Scenario)} or any(len(v)!=1 for v in values.values()):
        raise ValueError("Unexpected or repeated scenario option")
    options={k:v[0] for k,v in values.items()}
    for name in ("outage","closure"):
        if name in options:
            if options[name] not in ("true","false"):
                raise ValueError("Expected true or false")
            options[name]=options[name]=="true"
    if "seed" in options:
        if len(options["seed"])!=4 or not options["seed"].isascii() or not options["seed"].isdigit():
            raise ValueError("Seed must be an integer from 1000 to 1999")
        options["seed"]=int(options["seed"])
    return Scenario(**options)


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url=urlsplit(self.path)
        if url.path=="/api/replay":
            try:
                payload=replay(scenario(url.query))
            except ValueError as error:
                self.send_bytes(400,"application/json",json.dumps({"error":str(error)}).encode())
                return
            self.send_bytes(200,"application/json",json.dumps(payload,separators=(",",":")).encode())
            return
        name="index.html" if url.path=="/" else url.path.removeprefix("/")
        path=(DIST/name).resolve()
        if not path.is_relative_to(DIST.resolve()) or not path.is_file():
            self.send_error(404)
            return
        content_type={".js":"text/javascript",".css":"text/css"}.get(path.suffix)
        self.send_bytes(200,content_type or mimetypes.guess_type(name)[0] or "application/octet-stream",
                        path.read_bytes())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8067)
    args=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        print(f"Warehouse replay: http://127.0.0.1:{server.server_port}",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
