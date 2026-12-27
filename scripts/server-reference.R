# pull just the calculations out of the server, no browser or shiny session needed
statement <- function(exprs, op, target) {
  matches <- Filter(function(x) is.call(x) && identical(x[[1]], as.name(op)) &&
                     identical(x[[2]], target), exprs)
  stopifnot(length(matches) == 1L)
  matches[[1]][[3]]
}
app <- as.list(parse("inst/shiny/iOmicsPASSplus/app.R"))
server <- as.list(statement(app, "<-", quote(server))[[3]])[-1]
server_fn <- function(expr) eval(call("function", NULL, expr), envir = parent.frame())
reactive_fn <- function(name) server_fn(statement(server, "<-", as.name(name))[[2]])
'%||%' <- function(x, y) if (!is.null(x)) x else y
req <- incProgress <- function(...) invisible()
withProgress <- function(message, value, expr) force(expr)
showNotification <- function(text, type, ...) if (type == "error") stop(text)
rv <- new.env()
read <- function(path) read.delim(path, check.names = FALSE, as.is = TRUE)
write <- function(x, path) write.table(x, path, sep = "\t", row.names = FALSE, quote = FALSE)
run <- function(cmd, args) stopifnot(system2(cmd, shQuote(args)) == 0)
