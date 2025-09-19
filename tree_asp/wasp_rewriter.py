import sys

if len(sys.argv) != 3:
    print("Usage: python3 %s encoding facts" % sys.argv[0])
    exit(1)

f = open(sys.argv[1], "r")
for i in f.readlines():
    print(i.strip())
f.close()
f = open(sys.argv[2], "r")
for i in f.readlines():
    res = i.split(".")
    print("%s :- __debug__(%s)." % (res[0], res[0]))
    print("{__debug__(%s)}." % res[0])
print("#show __debug__/1.")
f.close()