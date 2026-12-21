#!/usr/bin/env python3

import urllib.request
import hashlib
import os

def main():
    name = "mishhvar"
    hash = "f2c077ffdbc17e8358beffb9f52468770a70f8e5477a6ab6c806b73bb230fcdf"
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets", f"{name}.nnue")

    os.makedirs(os.path.dirname(path), exist_ok=True)

    try:
        if hashlib.sha256(open(path, "rb").read()).digest().hex() == hash:
            print("Net already exists!")
            return
    except OSError:
        pass

    print(f"Downloading net {name} to {path}")
    net = urllib.request.urlopen(
        f"https://github.com/Silverrzz/sable-nets/releases/download/{name}/{name}.nnue"
    ).read()
    if hashlib.sha256(net).digest().hex() != hash:
        print("Invalid hash!")
        exit(1)
    open(path, "wb").write(net)

if __name__ == "__main__":
    main()
