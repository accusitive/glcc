[(line_comment) (block_comment)] @comment
(string) @string
(number) @number
(boolean) @boolean
[(keyword) "fn" "export" "struct" "domain" "enum" "feature" "interface" "type" "const" "module" "using" "import"] @keyword
[(operator) "="] @operator
["(" ")" "{" "}" "[" "]"] @punctuation.bracket
["," ";" ":" "."] @punctuation.delimiter

(function_declaration name: (identifier) @function)
(aggregate_declaration name: (identifier) @type)
(alias_declaration name: (identifier) @type)
(constant_declaration name: (identifier) @constant)
(module_declaration name: (identifier) @module)
(attribute name: (identifier) @attribute)
(_ "." . (identifier) @property)
(_ (identifier) @function . (parentheses))
((identifier) @type.builtin
 (#match? @type.builtin "^((b(8|16|32)|[iu](8|16|32|64)|f(16|32))(x[2-4](x[2-4])?)?|sampler|array|table|layer|vector|matrix|image|sampled|texture)$"))
((identifier) @type (#match? @type "(^|::)[A-Z][a-z]"))
