mods=['ase','torch','mace','ase_mc','pymatgen','matplotlib']
for m in mods:
    try:
        __import__(m)
        print(m,'OK')
    except Exception as e:
        print(m,'ERR',repr(e))
