invalid(N2) :- literal_set_size(N1,S1),literal_set_size(N2,S2),S1>S2,
               Cn = #count{C2 : C1=C2,literal_set(N1,C1),literal_set(N2,C2)},
               Cn = S2.
valid(N) :- literal_set(N,_),not invalid(N).
#show valid/1.