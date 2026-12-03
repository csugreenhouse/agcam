import pytest

def failer():
    assert 1 == 2 
    return

if __name__ == "__main__":
    failer()