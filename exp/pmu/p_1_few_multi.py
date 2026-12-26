# several scripts in one turn of the queue: SCRIPT ARGS.. -- SCRIPT ARGS.. ; stops starting new ones after 130 s
t_multi = pc(); jobs_ = " ".join(args).split(" -- ")
for j_ in jobs_:
    if pc() - t_multi > 130: print("no time left for: " + j_); continue
    a_ = j_.split(); print(f"## {j_}", flush=True); exec(compile(open(a_[0]).read(), a_[0], "exec"), dict(globals(), args=a_[1:]))
