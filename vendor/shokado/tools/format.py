#!/usr/bin/env python3
# Formatter for the C sources of the library, the tools, and the test suite. Lines wider than 100
# columns and sibling ternaries on one condition are reported. With --check, the files needing
# formatting are listed and nothing is written.
import re
import sys
from pathlib import Path

WIDTH = 100
TAB = 2


def width(line):
	tabs = len(line) - len(line.lstrip('\t'))
	return tabs * TAB + len(line) - tabs


def blank(text):
	out = []
	quote = None
	escape = False
	comment = False
	for i, c in enumerate(text):
		if comment:
			comment = c != '\n'
			out.append(c if c == '\n' else ' ')
			continue
		if quote:
			if escape:
				escape = False
			elif c == '\\':
				escape = True
			elif c == quote:
				quote = None
				out.append(c)
				continue
			out.append(' ')
			continue
		if c == '/' and text[i + 1:i + 2] == '/' and \
			text[i - 1:i] != '/':
			out.append('/')
			continue
		if c == '/' and text[i - 1:i] == '/':
			comment = True
			out.append('/')
			continue
		if c in '"\'':
			quote = c
		out.append(c)
	return ''.join(out)


def balance(text, open_char, close_char):
	text = blank(text)
	return text.count(open_char) - text.count(close_char)


def split_params(text):
	params = []
	depth = 0
	start = 0
	masked = blank(text)
	for i, c in enumerate(masked):
		if c in '([':
			depth += 1
		elif c in ')]':
			depth -= 1
		elif c == ',' and depth == 0:
			params.append(text[start:i].strip())
			start = i + 1
	last = text[start:].strip()
	if last:
		params.append(last)
	return params


def matching(text, start):
	masked = blank(text)
	depth = 0
	for i in range(start, len(masked)):
		if masked[i] == '(':
			depth += 1
		elif masked[i] == ')':
			depth -= 1
			if depth == 0:
				return i
	return -1


def reflow(indent, head, params, tail):
	close = ')' + tail
	if not params:
		return [indent + head + close]
	lines = []
	line = indent + head + params[0]
	pad = indent + ' ' * len(head)
	for index, param in enumerate(params[1:], 1):
		ending = close if index == len(params) - 1 else ','
		if width(line + ', ' + param + ending) <= WIDTH:
			line += ', ' + param
		else:
			lines.append(line + ',')
			line = pad + param
	lines.append(line + close)
	return lines


def collapse(text):
	return re.sub(r'\s+', ' ', text).strip()


def function(statement, definition):
	joined = collapse(' '.join(statement))
	if definition and joined.endswith('{'):
		joined = joined[:-1].rstrip()
	masked = blank(joined)
	pointer = re.search(r'\(\s*\*\s*\w+\s*\)\s*\(', masked)
	if pointer and joined.startswith('typedef'):
		open_index = pointer.end() - 1
		head = joined[:open_index + 1]
		prefix = None
	elif joined.startswith('typedef'):
		return None
	else:
		open_index = masked.find('(')
		name = re.search(r'(\w+)\s*$', joined[:open_index])
		if not name:
			return None
		prefix = joined[:name.start()].strip()
		if not prefix or '=' in prefix or prefix.startswith('#'):
			return None
		head = name.group(1) + '('
	close_index = matching(joined, open_index)
	if close_index < 0:
		return None
	params = split_params(joined[open_index + 1:close_index])
	tail = joined[close_index + 1:].strip()
	if prefix is not None:
		head = prefix + ' ' + head
	if definition:
		if tail:
			return None
		lines = reflow('', head, params, ' {')
		if len(lines) == 1 and width(lines[0]) <= WIDTH:
			return lines
		return reflow('', head, params, '') + ['{']
	if tail.startswith('('):
		return None
	if tail and tail[0] not in ';,':
		tail = ' ' + tail
	return reflow('', head, params, tail)


def functions(lines):
	out = []
	depth = 0
	i = 0
	while i < len(lines):
		line = lines[i]
		if line.endswith('\\') or line.startswith('#'):
			while i < len(lines) and lines[i].endswith('\\'):
				out.append(lines[i])
				i += 1
			if i < len(lines):
				out.append(lines[i])
				i += 1
			continue
		top = depth == 0 and line[:1] not in ('', '\t', ' ', '}', '{')
		split = top and '(' not in blank(line) and i + 1 < len(lines) and \
			re.match(r'^\w+\(', lines[i + 1]) is not None and \
			not line.rstrip().endswith((';', '{', ','))
		if not top or ('(' not in blank(line) and not split):
			depth += balance(line, '{', '}')
			out.append(line)
			i += 1
			continue
		j = i + 1 if split else i
		parens = balance(lines[j], '(', ')')
		while parens > 0 and j + 1 < len(lines):
			j += 1
			parens += balance(lines[j], '(', ')')
		statement = lines[i:j + 1]
		last = statement[-1].rstrip()
		following = lines[j + 1] if j + 1 < len(lines) else ''
		attached = last.endswith(') {')
		definition = attached or (last.endswith(')') and following == '{')
		result = None
		if definition or last.endswith(';'):
			result = function(statement, definition)
		if result is None:
			for piece in statement:
				depth += balance(piece, '{', '}')
			out.extend(statement)
			i = j + 1
			continue
		out.extend(result)
		i = j + 1
		if definition:
			depth += 1
			i += 0 if attached else 1
	return out


OPENER = re.compile(r'^(\t*)(?:typedef\s+)?(?:struct|union)\b[^;=()]*\{$')
MEMBER = re.compile(r'^(.*\S)\s+(\**\w+(?:\s*\[[^\]]*\])*(?:\s*:\s*\w+)?;)$')


def member(text):
	masked = blank(text)
	pointer = masked.find('(*')
	if pointer > 0:
		return text[:pointer].rstrip(), text[pointer:]
	match = MEMBER.match(text)
	if not match:
		return None
	return match.group(1), match.group(2)


def uncomment(line):
	index = blank(line).find('//')
	if index < 0:
		return line, ''
	return line[:index].rstrip(), line[index:]


def block(lines, start, out):
	indent = OPENER.match(lines[start]).group(1)
	inner = indent + '\t'
	out.append(lines[start])
	entries = []
	k = start + 1
	while k < len(lines):
		line = lines[k]
		if line.startswith(indent + '}') and not line.startswith(inner):
			break
		if OPENER.match(line) and line.startswith(inner) and \
			not line.startswith(inner + '\t'):
			nested = []
			k = block(lines, k, nested)
			entries.append(('raw', nested))
			continue
		if line.strip().startswith('//'):
			entries.append(('raw', [line]))
			k += 1
			continue
		j = k
		parens = balance(line, '(', ')')
		while (parens > 0 or not uncomment(lines[j])[0].endswith(';')) and \
			j + 1 < len(lines) and lines[j].startswith(inner):
			j += 1
			parens += balance(lines[j], '(', ')')
		statement = lines[k:j + 1]
		code, comment = uncomment(statement[-1])
		joined = collapse(' '.join(statement[:-1] + [code]))
		parts = member(joined) if line.startswith(inner) else None
		entries.append(('member', parts, statement, comment))
		k = j + 1
	members = [e for e in entries if e[0] == 'member' and e[1]]
	column = max([len(e[1][0]) for e in members] or [0])
	note = max([column + 1 + len(e[1][1]) for e in members
		if e[3] and not e[1][1].startswith('(*')] or [0])
	for entry in entries:
		if entry[0] == 'raw':
			out.extend(entry[1])
			continue
		parts, statement = entry[1], entry[2]
		if not parts:
			out.extend(statement)
			continue
		kind, declarator = parts
		head = kind.ljust(column) + ' '
		if declarator.startswith('(*'):
			masked = blank(declarator)
			open_index = masked.find('(', masked.find(')'))
			close_index = matching(declarator, open_index)
			params = split_params(declarator[open_index + 1:close_index])
			tail = declarator[close_index + 1:].strip()
			wrapped = reflow(inner, head + declarator[:open_index + 1], params,
				tail)
			if entry[3]:
				wrapped[-1] += ' ' + entry[3]
			out.extend(wrapped)
		elif entry[3]:
			out.append(inner + (head + declarator).ljust(note) + ' ' + entry[3])
		else:
			out.append(inner + head + declarator)
	if k < len(lines):
		out.append(lines[k])
	return k + 1


def structures(lines):
	out = []
	k = 0
	while k < len(lines):
		if OPENER.match(lines[k]):
			k = block(lines, k, out)
		else:
			out.append(lines[k])
			k += 1
	return out


CONDITION = re.compile(r'^(\t+)(?:\} else )?(?:if|for|while|switch) \(')


def conditions(lines):
	out = []
	i = 0
	while i < len(lines):
		line = lines[i]
		match = CONDITION.match(line)
		if not match or balance(line, '(', ')') <= 0:
			out.append(line)
			i += 1
			continue
		j = i
		parens = balance(line, '(', ')')
		while parens > 0 and j + 1 < len(lines):
			j += 1
			parens += balance(lines[j], '(', ')')
		statement = lines[i:j + 1]
		if statement[-1].endswith(') {'):
			statement[-1] = statement[-1][:-2]
			statement.append(match.group(1) + '{')
		out.extend(statement)
		i = j + 1
	return out


BINARY = ('&&', '||', '==', '!=', '<=', '>=', '<<', '>>', '+', '-', '*', '/',
	'%', '&', '|', '^', '<', '>')
LABEL = re.compile(r'^\s*(case\b.*|default|\w+):$')


def trailing(line):
	code, comment = uncomment(line)
	stripped = code.rstrip()
	if comment:
		return None
	for op in BINARY:
		if stripped.endswith(' ' + op):
			before = stripped[:-len(op)].rstrip()
			if before and before[-1] not in '(,=?:' and not before.endswith(
				tuple(' ' + o for o in BINARY)):
				return op
	return None


def statement_end(line):
	stripped = line.rstrip()
	return stripped.endswith((';', '{', '}')) or LABEL.match(stripped) or \
		stripped.lstrip().startswith('//') or \
		stripped.endswith('\\') or stripped.lstrip().startswith('#')


def group(lines, start):
	end = start
	while not statement_end(lines[end]) and end + 1 < len(lines) and \
		lines[end + 1].strip() and not lines[end + 1].lstrip().startswith('#'):
		end += 1
	return end


def chain_start(lines, start, row):
	joined = ''
	places = []
	for k in range(start, row + 1):
		for c, ch in enumerate(lines[k]):
			places.append((k, c))
			joined += ch
		places.append((k, len(lines[k])))
		joined += ' '
	masked = blank(joined)
	i = len(masked.rstrip()) - 1
	while i >= 0 and masked[i] not in ' \t':
		i -= 1
	depth = 0
	while i >= 0:
		c = masked[i]
		if c in ')]}':
			depth += 1
		elif c in '([{':
			if depth == 0:
				break
			depth -= 1
		elif depth == 0 and c in ',;?:':
			break
		elif depth == 0 and c == '=' and masked[i - 1:i] not in ('=', '!', '<',
			'>') and masked[i + 1:i + 2] != '=':
			break
		elif depth == 0 and masked[max(0, i - 5):i + 1] == 'return' and \
			(i < 6 or not masked[i - 6].isalnum()):
			break
		i -= 1
	i += 1
	while i < len(masked) and masked[i] in ' \t':
		i += 1
	return places[i]


def wrap(prefix, rest, text):
	lines = []
	while width(prefix + text) > WIDTH:
		masked = blank(text)
		cut = -1
		for match in re.finditer(', ', masked):
			if width(prefix + text[:match.start() + 1]) <= WIDTH:
				cut = match.start() + 1
		if cut < 0:
			return None
		lines.append(prefix + text[:cut])
		text = text[cut:].lstrip()
		prefix = rest
	lines.append(prefix + text)
	return lines


def place(out, row, end, op, tabs, pad):
	last = row + 1
	while last < end and not trailing(out[last]):
		last += 1
	aligned = '\t' * tabs + ' ' * (pad if pad >= 0 else pad + len(op) + 1) + op + ' '
	first = aligned + out[row + 1].lstrip()
	if width(first) <= WIDTH:
		return [first], row + 2
	text = ' '.join(line.strip() for line in out[row + 1:last + 1])
	lines = wrap(aligned, '\t' * (tabs + 1), text)
	if lines and all(width(line) <= WIDTH for line in lines):
		return lines, last + 1
	return ['\t' * (tabs + 1) + op + ' ' + out[row + 1].lstrip()], row + 2


def operators(lines):
	out = list(lines)
	k = 0
	while k < len(out):
		line = out[k]
		if not line.startswith('\t') or line.lstrip().startswith('#') or \
			(k > 0 and not statement_end(out[k - 1]) and out[k - 1].strip() and
			out[k - 1].startswith('\t')):
			k += 1
			continue
		start = k
		end = group(out, start)
		row = start
		while row < end:
			op = trailing(out[row])
			if not op:
				row += 1
				continue
			line_index, column = chain_start(out, start, row)
			anchor = out[line_index]
			tabs = len(anchor) - len(anchor.lstrip('\t'))
			pad = column - tabs - len(op) - 1
			out[row] = out[row].rstrip()[:-len(op)].rstrip()
			new, after = place(out, row, end, op, tabs, pad)
			out[row + 1:after] = new
			end += len(new) - (after - row - 1)
			row += 1
		k = end + 1
	return out


def ternary(masked, start, end):
	depth = 0
	question = -1
	for i in range(start, end):
		c = masked[i]
		if c in '([{':
			depth += 1
		elif c in ')]}':
			depth -= 1
		elif c == '?' and depth == 0:
			question = i
			break
	if question < 0:
		return None
	depth = 0
	nest = 0
	for j in range(question + 1, end):
		c = masked[j]
		if c in '([{':
			depth += 1
		elif c in ')]}':
			depth -= 1
		elif depth == 0 and c == '?':
			nest += 1
		elif depth == 0 and c == ':':
			if nest == 0:
				return question, j
			nest -= 1
	return None


def operand_start(masked, question):
	b = question - 1
	depth = 0
	while b >= 0:
		c = masked[b]
		if c in ')]}':
			depth += 1
		elif c in '([{':
			if depth == 0:
				return b + 1, c
			depth -= 1
		elif depth == 0 and c in ';,?:':
			return b + 1, c
		elif depth == 0 and c == '=' and masked[b - 1:b] not in ('=', '!', '<', '>') and \
			masked[b + 1:b + 2] != '=':
			return b + 1, '='
		elif depth == 0 and masked[max(0, b - 5):b + 1] == 'return' and \
			(b < 6 or not (masked[b - 6].isalnum() or masked[b - 6] == '_')):
			return b + 1, 'return'
		b -= 1
	return 0, ''


def operand_end(masked, colon):
	depth = 0
	nest = 0
	for j in range(colon + 1, len(masked)):
		c = masked[j]
		if c in '([{':
			depth += 1
		elif c in ')]}':
			if depth == 0:
				return j
			depth -= 1
		elif depth == 0 and c == '?':
			nest += 1
		elif depth == 0 and c == ':':
			if nest == 0:
				return j
			nest -= 1
		elif depth == 0 and c in ';,':
			return j
	return len(masked)


def join(pieces):
	out = ''
	for piece in pieces:
		piece = piece.strip()
		if not piece:
			continue
		elif not out:
			out = piece
		elif out.endswith(('(', '[')) or piece.startswith((')', ']', ',', ';')):
			out += piece
		else:
			out += ' ' + piece
	return out


def branch(text):
	found = ternary(blank(text), 0, len(text))
	if not found:
		return text
	question, colon = found
	return (text[:question], branch(text[question + 1:colon]), branch(text[colon + 1:]))


# A part that doesn't fit when joined keeps its own line breaks. An operator starting one of its
# lines goes back to the end of the line before, where the pass for operators finds and aligns it.
def put(out, piece, indent, mark, suffix):
	joined = join(piece.split('\n'))
	line = indent + mark + joined + suffix
	pieces = [part.strip() for part in piece.split('\n') if part.strip()]
	if width(line) <= WIDTH:
		out.append(line)
		return
	elif len(pieces) > 1:
		lines = [indent + mark + pieces[0]]
		for part in pieces[1:]:
			op = next((o for o in BINARY if part.startswith(o + ' ')), None)
			if op:
				lines[-1] += ' ' + op
				part = part[len(op):].strip()
			lines.append(indent + '\t' + part)
		lines[-1] += suffix
		out.extend(lines)
		return
	for split in (logical, wrap):
		wrapped = split(indent + mark, indent + '\t', joined + suffix)
		if wrapped and all(width(part) <= WIDTH for part in wrapped):
			out.extend(wrapped)
			return
	out.append(line)


# Breaks after the last && or || outside parentheses that keeps each line in the width.
def logical(prefix, rest, text):
	lines = []
	while width(prefix + text) > WIDTH:
		masked = blank(text)
		cut = -1
		depth = 0
		for i, c in enumerate(masked):
			if c in '([{':
				depth += 1
			elif c in ')]}':
				depth -= 1
			elif depth == 0 and masked[i:i + 4] in (' || ', ' && ') and \
				width(prefix + text[:i + 3]) <= WIDTH:
				cut = i
		if cut < 0:
			return None
		lines.append(prefix + text[:cut + 3])
		text = text[cut + 4:]
		prefix = rest
	lines.append(prefix + text)
	return lines


def emit(out, node, tabs, mark, suffix):
	indent = '\t' * tabs
	if isinstance(node, tuple):
		put(out, node[0], indent, mark, '')
		emit(out, node[1], tabs + 1, '? ', '')
		emit(out, node[2], tabs + 1, ': ', suffix)
		return
	put(out, node, indent, mark, suffix)


def comma(masked, start, end):
	depth = 0
	for i in range(start, end):
		c = masked[i]
		if c in '([{':
			depth += 1
		elif c in ')]}':
			depth -= 1
		elif c == ',' and depth == 0:
			return True
	return False


# A ternary that is the whole value of an assignment or a return goes on one line if it fits.
# Otherwise its condition ends the line and each arm starts one with ? or :, one tab further in.
# A ternary with another in an arm is always split, and the other stays on one line in parentheses.
def layout(statement):
	text = '\n'.join(statement)
	masked = blank(text)
	if '//' in masked or any(line.endswith('\\') for line in statement):
		return None
	end = len(masked.rstrip())
	if not masked[:end].endswith(';'):
		return None
	found = ternary(masked, 0, end)
	if not found:
		return None
	question, colon = found
	_, before = operand_start(masked, question)
	if before not in ('=', 'return') or comma(masked, colon + 1, end - 1):
		return None
	tabs = len(statement[0]) - len(statement[0].lstrip('\t'))
	indent = '\t' * tabs
	whole = indent + join(statement)
	if width(whole) <= WIDTH and '?' not in masked[question + 1:end]:
		return [whole]
	head = text[:question].rstrip().split('\n')
	joined = indent + join(head)
	out = [joined] if width(joined) <= WIDTH else [line.rstrip() for line in head]
	emit(out, branch(text[question + 1:colon]), tabs + 1, '? ', '')
	emit(out, branch(text[colon + 1:end - 1]), tabs + 1, ': ', ';')
	return out


def ternaries(lines):
	out = []
	k = 0
	while k < len(lines):
		line = lines[k]
		after = not out or statement_end(out[-1]) or not out[-1].strip() or \
			not out[-1].startswith('\t')
		if not line.startswith('\t') or not after or line.lstrip().startswith('#') or \
			CONDITION.match(line):
			out.append(line)
			k += 1
			continue
		end = group(lines, k)
		statement = lines[k:end + 1]
		result = layout(statement)
		out.extend(result if result is not None else statement)
		k = end + 1
	return out


def leads(masked, i):
	start = masked.rfind('\n', 0, i) + 1
	return masked[start:i].strip(' \t') == '', start


# Ternaries left for a person: one in the condition of an if, while, or switch, to hoist into a
# local SKDBool, and one over several lines where the ? and : don't start lines at the same depth.
def ternary_problems(text):
	masked = blank(text)
	problems = []
	for match in re.finditer(r'\b(if|while|switch)\s*\(', masked):
		close = matching(masked, match.end() - 1)
		if close > 0 and '?' in masked[match.end():close]:
			problems.append((masked.count('\n', 0, match.start()) + 1, 'a ternary in a condition'))
	for i, c in enumerate(masked):
		if c != '?':
			continue
		start, _ = operand_start(masked, i)
		while masked[start] in ' \t\n':
			start += 1
		found = ternary(masked, i, len(masked))
		if not found or found[0] != i or '\n' not in masked[start:found[1]]:
			continue
		starts, question = leads(masked, i)
		begins, colon = leads(masked, found[1])
		if not starts or not begins or masked[question:i] != masked[colon:found[1]]:
			problems.append((masked.count('\n', 0, i) + 1, 'a ternary over several lines'))
	spans = []
	for i, c in enumerate(masked):
		found = ternary(masked, i, len(masked)) if c == '?' else None
		if found and found[0] == i:
			start, mark = operand_start(masked, i)
			spans.append((start, operand_end(masked, found[1]), i, mark))
	for start, end, question, mark in spans:
		if any(s < start and end <= e or s <= start and end < e for s, e, _, _ in spans):
			continue
		inner = [span for span in spans if span[2] != question and start <= span[0] and span[1] <= end]
		line = masked.count('\n', 0, question) + 1
		if len(inner) > 1:
			problems.append((line, 'more than two ternaries in one expression'))
		elif inner and ('\n' not in masked[start:end] or '\n' in masked[inner[0][0]:inner[0][1]]
		                or inner[0][3] != '('):
			problems.append((line, 'a nested ternary not on one line in parentheses'))
	return problems


def format_text(text):
	lines = text.split('\n')
	return '\n'.join(conditions(operators(ternaries(structures(functions(lines))))))


def main(argv):
	check = '--check' in argv
	root = Path(__file__).resolve().parent.parent
	paths = (sorted(root.glob('src/lib/shokado/*.[ch]'))
	         + sorted(root.glob('src/lib/shokado/math/*.inl'))
	         + sorted(root.glob('src/lib/bento/*.[ch]'))
	         + sorted(root.glob('src/bin/*.[ch]'))
	         + sorted(root.glob('test/src/*.[ch]')))
	changed = []
	wide = []
	problems = []
	for path in paths:
		text = path.read_text()
		formatted = format_text(text)
		for number, what in ternary_problems(formatted):
			problems.append('%s: %s:%d' % (what, path.relative_to(root), number))
		for number, line in enumerate(formatted.split('\n'), 1):
			code, comment = uncomment(line)
			noted = comment and code.startswith('\t') \
				and (code.endswith((';', ',')) or code.strip().isidentifier())
			if width(line) > WIDTH and not (noted and width(code) <= WIDTH):
				wide.append('%s:%d' % (path.relative_to(root), number))
		if formatted != text:
			changed.append(str(path.relative_to(root)))
			if not check:
				path.write_text(formatted)
	for name in changed:
		print(('needs formatting: ' if check else 'formatted: ') + name)
	for spot in wide:
		print('wider than %d columns: %s' % (WIDTH, spot))
	for problem in problems:
		print(problem)
	return 1 if (check and changed) or wide or problems else 0


if __name__ == '__main__':
	sys.exit(main(sys.argv[1:]))
