# Test entry point: call main and exit with its return value.
	.abiversion 1
	.text
	.globl _start
	.type _start,@notype
_start:
	bl main
	li 0, 1
	sc
