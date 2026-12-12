import py7zr

archive = py7zr.SevenZipFile("GPJATK.7z")
names = archive.getnames()

videos = []
for name in names:
    if "/Images/" in name and name.endswith(".avi"):
        videos.append(name)

print(len(videos), "videos")

archive.extract(path=".", targets=videos)
archive.close()