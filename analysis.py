import complex_num as complex

x = complex.vectors(10,40)
print(x.format_polar(precision=2))
print(x.format_rectangular(precision=2))
print(x.conjugate().format_rectangular(precision=2))